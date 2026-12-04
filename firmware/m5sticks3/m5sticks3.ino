#include <M5Unified.h>
#include <WiFi.h>
#include <HTTPClient.h>
#include <ArduinoJson.h>
#include <time.h>

#include <math.h>
#include <stdio.h>
#include <string.h>

#include "config.h"
#include "esp_heap_caps.h"

namespace {

#define BOUNDARY "----M5StickS3DialectBoundary"
constexpr size_t kMaxWavBytes = 44 + SAMPLE_RATE * sizeof(int16_t) * MAX_SECONDS;
constexpr uint8_t kRecStart = 1 << 0;
constexpr uint8_t kRecStop = 1 << 1;

enum class State { Idle, Recording, Uploading, Result, Error };
enum class EventType { RecordDone, UploadDone, FeedbackDone };
enum class JobType { Upload, Feedback };

struct UnderstandResult {
    char sample_id[64] = "";
    char raw_text[256] = "";
    char normalized_text[256] = "";
    char intent[32] = "";
    char status[32] = "";
    char reply_text[256] = "";
    char location[32] = "";
    char device[32] = "";
    char action[32] = "";
    float confidence = 0.0f;
    bool needs_confirmation = false;
};

struct AppEvent {
    EventType type;
    bool ok = false;
    UnderstandResult result;
};

struct UploadJob {
    JobType type;
    char sample_id[64];
    bool correct = false;
};

State s_state = State::Idle;
uint8_t *s_wav = nullptr;
uint32_t s_recorded_samples = 0;
volatile uint8_t s_level = 0;
volatile uint32_t s_elapsed_ms = 0;
char s_sample_id[64] = "";
UnderstandResult s_result;
EventGroupHandle_t s_rec_events;
QueueHandle_t s_upload_queue;
QueueHandle_t s_app_events;
unsigned long s_last_wifi_attempt = 0;
bool s_time_configured = false;
uint32_t s_sequence = 0;
uint32_t s_chip_suffix = 0;

void writeLE16(uint8_t *p, uint16_t v)
{
    p[0] = v & 0xff;
    p[1] = v >> 8;
}

void writeLE32(uint8_t *p, uint32_t v)
{
    p[0] = v & 0xff;
    p[1] = (v >> 8) & 0xff;
    p[2] = (v >> 16) & 0xff;
    p[3] = v >> 24;
}

void writeWavHeader(uint32_t samples)
{
    const uint32_t data_bytes = samples * sizeof(int16_t);
    memcpy(s_wav, "RIFF", 4);
    writeLE32(s_wav + 4, 36 + data_bytes);
    memcpy(s_wav + 8, "WAVEfmt ", 8);
    writeLE32(s_wav + 16, 16);
    writeLE16(s_wav + 20, 1);
    writeLE16(s_wav + 22, 1);
    writeLE32(s_wav + 24, SAMPLE_RATE);
    writeLE32(s_wav + 28, SAMPLE_RATE * sizeof(int16_t));
    writeLE16(s_wav + 32, sizeof(int16_t));
    writeLE16(s_wav + 34, 16);
    memcpy(s_wav + 36, "data", 4);
    writeLE32(s_wav + 40, data_bytes);
}

void makeSampleId()
{
    time_t now = time(nullptr);
    if (now > 1700000000) {
        struct tm tmv;
        gmtime_r(&now, &tmv);
        char stamp[24];
        strftime(stamp, sizeof(stamp), "%Y%m%d_%H%M%S", &tmv);
        snprintf(s_sample_id, sizeof(s_sample_id), "m5_%06lx_%s_%03u",
                 static_cast<unsigned long>(s_chip_suffix), stamp,
                 static_cast<unsigned>(s_sequence++ % 1000));
    } else {
        snprintf(s_sample_id, sizeof(s_sample_id), "m5_%06lx_%06lu_%03u",
                 static_cast<unsigned long>(s_chip_suffix), millis() / 1000,
                 static_cast<unsigned>(s_sequence++ % 1000));
    }
}

void recordTask(void *)
{
    for (;;) {
        xEventGroupWaitBits(s_rec_events, kRecStart, pdTRUE, pdTRUE, portMAX_DELAY);
        s_recorded_samples = 0;
        s_level = 0;
        s_elapsed_ms = 0;
        AppEvent event = { .type = EventType::RecordDone, .ok = false };

        if (!M5.Mic.begin()) {
            M5.Mic.end();
            xQueueSend(s_app_events, &event, portMAX_DELAY);
            continue;
        }

        const unsigned long started = millis();
        while (!(xEventGroupGetBits(s_rec_events) & kRecStop)) {
            if (s_recorded_samples + REC_CHUNK_SAMPLES > SAMPLE_RATE * MAX_SECONDS) {
                break;
            }
            int16_t *chunk = reinterpret_cast<int16_t *>(
                s_wav + 44 + s_recorded_samples * sizeof(int16_t));
            if (!M5.Mic.record(chunk, REC_CHUNK_SAMPLES, SAMPLE_RATE)) {
                break;
            }
            int64_t sum = 0;
            for (size_t i = 0; i < REC_CHUNK_SAMPLES; ++i) {
                sum += static_cast<int32_t>(chunk[i]) * chunk[i];
            }
            const uint32_t rms = static_cast<uint32_t>(sqrt(static_cast<double>(sum) / REC_CHUNK_SAMPLES));
            uint32_t level = rms * 100 / 3000;
            s_level = level > 100 ? 100 : level;
            s_recorded_samples += REC_CHUNK_SAMPLES;
            s_elapsed_ms = millis() - started;
        }
        M5.Mic.end();
        xEventGroupClearBits(s_rec_events, kRecStop);

        if (s_recorded_samples > 0) {
            writeWavHeader(s_recorded_samples);
            makeSampleId();
            event.ok = true;
        }
        xQueueSend(s_app_events, &event, portMAX_DELAY);
    }
}

bool parseResult(const String &payload, UnderstandResult *result)
{
    if (payload.length() == 0 || payload.length() > 8192) return false;
    JsonDocument doc;
    if (deserializeJson(doc, payload) != DeserializationError::Ok) return false;
    if (!doc["sample_id"].is<const char *>() || !doc["status"].is<const char *>()) return false;

    const char *sample_id = doc["sample_id"];
    if (strcmp(sample_id, s_sample_id) != 0) return false;
    snprintf(result->sample_id, sizeof(result->sample_id), "%s", sample_id);
    snprintf(result->raw_text, sizeof(result->raw_text), "%s", doc["raw_text"] | "");
    snprintf(result->normalized_text, sizeof(result->normalized_text), "%s", doc["normalized_text"] | "");
    snprintf(result->intent, sizeof(result->intent), "%s", doc["intent"] | "");
    snprintf(result->status, sizeof(result->status), "%s", doc["status"] | "");
    snprintf(result->reply_text, sizeof(result->reply_text), "%s", doc["reply_text"] | "");
    result->confidence = doc["confidence"] | 0.0f;
    result->needs_confirmation = doc["needs_confirmation"] | false;

    JsonObjectConst slots = doc["slots"].as<JsonObjectConst>();
    snprintf(result->location, sizeof(result->location), "%s", slots["location"] | "");
    snprintf(result->device, sizeof(result->device), "%s", slots["device"] | "");
    snprintf(result->action, sizeof(result->action), "%s", slots["action"] | "");
    return true;
}

void uploadTask(void *)
{
    UploadJob job;
    for (;;) {
        if (xQueueReceive(s_upload_queue, &job, portMAX_DELAY) != pdTRUE) continue;
        AppEvent event = {
            .type = job.type == JobType::Upload ? EventType::UploadDone : EventType::FeedbackDone,
            .ok = false,
        };

        if (WiFi.status() != WL_CONNECTED) {
            xQueueSend(s_app_events, &event, portMAX_DELAY);
            continue;
        }

        HTTPClient http;
        char url[160];
        snprintf(url, sizeof(url), "%s/api/v1/speech/%s", CLOUD_BASE_URL,
                 job.type == JobType::Upload ? "understand" : "feedback");
        if (!http.begin(url)) {
            xQueueSend(s_app_events, &event, portMAX_DELAY);
            continue;
        }
        http.setConnectTimeout(10000);
        http.setTimeout(30000);
        http.addHeader("Content-Type", job.type == JobType::Upload
            ? "multipart/form-data; boundary=" BOUNDARY : "application/json");

        int status = 0;
        if (job.type == JobType::Upload) {
            time_t now = time(nullptr);
            struct tm tmv;
            gmtime_r(&now, &tmv);
            char timestamp[24];
            if (now > 1700000000) {
                strftime(timestamp, sizeof(timestamp), "%Y-%m-%dT%H:%M:%SZ", &tmv);
            } else {
                snprintf(timestamp, sizeof(timestamp), "1970-01-01T00:00:00Z");
            }
            const uint32_t wav_bytes = 44 + s_recorded_samples * sizeof(int16_t);
            char pre[768];
            const int pre_len = snprintf(pre, sizeof(pre),
                "--%s\r\nContent-Disposition: form-data; name=\"device_id\"\r\n\r\n%s\r\n"
                "--%s\r\nContent-Disposition: form-data; name=\"timestamp\"\r\n\r\n%s\r\n"
                "--%s\r\nContent-Disposition: form-data; name=\"sample_id\"\r\n\r\n%s\r\n"
                "--%s\r\nContent-Disposition: form-data; name=\"file\"; filename=\"%s.wav\"\r\n"
                "Content-Type: audio/wav\r\n\r\n",
                BOUNDARY, DEVICE_ID, BOUNDARY, timestamp, BOUNDARY, s_sample_id,
                BOUNDARY, s_sample_id);
            constexpr const char *post = "\r\n--" BOUNDARY "--\r\n";
            const size_t body_len = pre_len + wav_bytes + strlen(post);
            if (pre_len <= 0 || static_cast<size_t>(pre_len) >= sizeof(pre)) {
                xQueueSend(s_app_events, &event, portMAX_DELAY);
                continue;
            }

            uint8_t *body = static_cast<uint8_t *>(heap_caps_malloc(body_len, MALLOC_CAP_SPIRAM));
            if (!body) {
                xQueueSend(s_app_events, &event, portMAX_DELAY);
                continue;
            }
            memcpy(body, pre, pre_len);
            memcpy(body + pre_len, s_wav, wav_bytes);
            memcpy(body + pre_len + wav_bytes, post, strlen(post));
            status = http.POST(body, body_len);
            if (status == 200) {
                event.ok = parseResult(http.getString(), &event.result);
            }
            heap_caps_free(body);
        } else {
            char body[160];
            snprintf(body, sizeof(body), "{\"sample_id\":\"%s\",\"is_correct\":%s}",
                     job.sample_id, job.correct ? "true" : "false");
            status = http.POST(body);
            event.ok = status == 200;
        }
        http.end();
        Serial.printf("HTTP %s -> %d, ok=%d\n", url, status, event.ok);
        xQueueSend(s_app_events, &event, portMAX_DELAY);
    }
}

const char *statusLabel(const char *status)
{
    if (strcmp(status, "executed") == 0) return "执行成功";
    if (strcmp(status, "needs_confirmation") == 0) return "待确认";
    if (strcmp(status, "unsupported") == 0) return "非核心命令";
    if (strcmp(status, "failed") == 0) return "执行失败";
    return "未识别";
}

bool gatePassed(const UnderstandResult &result)
{
    return strcmp(result.intent, "device_control") == 0
        && strcmp(result.status, "executed") == 0
        && result.confidence >= CONFIDENCE_GATE;
}

void drawHeader(const char *title)
{
    M5.Display.fillScreen(TFT_BLACK);
    M5.Display.setTextColor(TFT_WHITE, TFT_BLACK);
    M5.Display.setCursor(6, 6);
    M5.Display.println(title);
    M5.Display.setTextColor(TFT_DARKGREY, TFT_BLACK);
    M5.Display.setCursor(6, 28);
    M5.Display.printf("WiFi:%s BAT:%d%%", WiFi.status() == WL_CONNECTED ? "OK" : "OFF",
                     M5.Power.getBatteryLevel());
    M5.Display.drawLine(0, 50, M5.Display.width(), 50, TFT_DARKGREY);
}

void drawIdle()
{
    drawHeader("方言语音终端");
    M5.Display.setTextColor(TFT_CYAN, TFT_BLACK);
    M5.Display.setCursor(10, 82);
    M5.Display.println("按住侧键 A");
    M5.Display.setCursor(10, 106);
    M5.Display.println("说话");
    M5.Display.setTextColor(TFT_WHITE, TFT_BLACK);
    M5.Display.setCursor(10, 150);
    M5.Display.println("松开结束 / 10秒");
    M5.Display.setCursor(10, 174);
    M5.Display.println("上传 PC 云端识别");
}

void drawRecording()
{
    drawHeader("正在录音");
    M5.Display.setTextColor(TFT_WHITE, TFT_BLACK);
    M5.Display.setCursor(8, 70);
    M5.Display.printf("%.1f 秒", s_elapsed_ms / 1000.0f);
    M5.Display.drawRect(8, 100, M5.Display.width() - 16, 18, TFT_WHITE);
    M5.Display.fillRect(10, 102, (M5.Display.width() - 20) * s_level / 100, 14, TFT_GREEN);
    M5.Display.setCursor(8, 146);
    M5.Display.println("松开结束");
    M5.Display.setCursor(8, 170);
    M5.Display.println("最长 10 秒");
}

void drawUploading(const char *message)
{
    drawHeader("端云协同");
    M5.Display.setTextColor(TFT_YELLOW, TFT_BLACK);
    M5.Display.setCursor(8, 82);
    M5.Display.println(message);
}

void drawResult()
{
    drawHeader(statusLabel(s_result.status));
    M5.Display.setTextColor(TFT_WHITE, TFT_BLACK);
    M5.Display.setCursor(6, 60);
    M5.Display.println(s_result.reply_text);
    M5.Display.setTextColor(TFT_DARKGREY, TFT_BLACK);
    M5.Display.setCursor(6, 144);
    M5.Display.printf("conf %.2f %s", s_result.confidence,
                     gatePassed(s_result) ? "CLOUD-EXEC" : "DISPLAY-ONLY");
    M5.Display.setCursor(6, 168);
    M5.Display.printf("%s/%s", s_result.device, s_result.action);
    M5.Display.drawLine(0, M5.Display.height() - 52, M5.Display.width(),
                        M5.Display.height() - 52, TFT_DARKGREY);
    M5.Display.setTextColor(TFT_GREEN, TFT_BLACK);
    M5.Display.setCursor(6, M5.Display.height() - 42);
    M5.Display.println("A: 正确");
    M5.Display.setTextColor(TFT_ORANGE, TFT_BLACK);
    M5.Display.setCursor(6, M5.Display.height() - 20);
    M5.Display.println("B: 识别有误");
}

void drawError(const char *message)
{
    drawHeader("出错了");
    M5.Display.setTextColor(TFT_ORANGE, TFT_BLACK);
    M5.Display.setCursor(6, 72);
    M5.Display.println(message);
    M5.Display.setTextColor(TFT_WHITE, TFT_BLACK);
    M5.Display.setCursor(6, M5.Display.height() - 36);
    M5.Display.println("按 A 键重试");
}

void startRecording()
{
    if (!s_wav || WiFi.status() != WL_CONNECTED) {
        drawError("WiFi 未连接");
        return;
    }
    xEventGroupClearBits(s_rec_events, kRecStop);
    s_state = State::Recording;
    drawRecording();
    xEventGroupSetBits(s_rec_events, kRecStart);
}

void stopRecording()
{
    if (s_state != State::Recording) return;
    xEventGroupSetBits(s_rec_events, kRecStop);
}

void sendFeedback(bool correct)
{
    UploadJob job = { .type = JobType::Feedback, .correct = correct };
    snprintf(job.sample_id, sizeof(job.sample_id), "%s", s_result.sample_id);
    if (xQueueSend(s_upload_queue, &job, pdMS_TO_TICKS(500)) != pdTRUE) {
        drawError("标注队列已满");
        return;
    }
    s_state = State::Uploading;
    drawUploading("正在回传标注...");
}

void updateInput()
{
    const bool button_pressed = M5.BtnA.wasPressed();
    const bool button_released = M5.BtnA.wasReleased();

    switch (s_state) {
    case State::Idle:
        if (button_pressed) startRecording();
        break;
    case State::Recording:
        if (button_released) stopRecording();
        break;
    case State::Result:
        if (M5.BtnA.wasClicked()) sendFeedback(true);
        else if (M5.BtnB.wasClicked()) sendFeedback(false);
        break;
    case State::Error:
        if (M5.BtnA.wasClicked()) {
            s_state = State::Idle;
            drawIdle();
        }
        break;
    case State::Uploading:
        break;
    }
}

void handleAppEvent(const AppEvent &event)
{
    switch (event.type) {
    case EventType::RecordDone: {
        if (!event.ok) {
            s_state = State::Error;
            drawError("录音失败，请重试");
            return;
        }
        UploadJob job = { .type = JobType::Upload, .correct = false };
        snprintf(job.sample_id, sizeof(job.sample_id), "%s", s_sample_id);
        if (xQueueSend(s_upload_queue, &job, pdMS_TO_TICKS(500)) != pdTRUE) {
            s_state = State::Error;
            drawError("上传队列已满");
            return;
        }
        s_state = State::Uploading;
        drawUploading("上传并识别中...");
        break;
    }
    case EventType::UploadDone:
        if (!event.ok) {
            s_state = State::Error;
            drawError("云端请求或解析失败");
            return;
        }
        s_result = event.result;
        s_state = State::Result;
        drawResult();
        Serial.printf("status=%s confidence=%.2f gate=%d raw=%s\n", s_result.status,
                      s_result.confidence, gatePassed(s_result), s_result.raw_text);
        break;
    case EventType::FeedbackDone:
        s_state = event.ok ? State::Idle : State::Error;
        if (event.ok) drawIdle();
        else drawError("标注回传失败");
        break;
    }
}

} // namespace

void setup()
{
    M5.begin();
    if (M5.Display.width() > M5.Display.height()) {
        M5.Display.setRotation(M5.Display.getRotation() ^ 1);
    }
    M5.Display.setFont(&fonts::efontCN_16);
    M5.Display.setTextSize(1);
    M5.Display.setBrightness(180);
    M5.Speaker.end();
    Serial.begin(115200);
    delay(200);
    s_chip_suffix = static_cast<uint32_t>(ESP.getEfuseMac() & 0xFFFFFF);

    s_wav = static_cast<uint8_t *>(heap_caps_malloc(kMaxWavBytes, MALLOC_CAP_SPIRAM));
    if (!s_wav) {
        M5.Display.println("PSRAM allocation failed");
        return;
    }
    s_rec_events = xEventGroupCreate();
    s_upload_queue = xQueueCreate(2, sizeof(UploadJob));
    s_app_events = xQueueCreate(4, sizeof(AppEvent));
    if (!s_rec_events || !s_upload_queue || !s_app_events) {
        M5.Display.println("Queue allocation failed");
        return;
    }
    xTaskCreatePinnedToCore(recordTask, "rec_cap", 4096, nullptr, 10, nullptr, 1);
    xTaskCreatePinnedToCore(uploadTask, "net_up", 8192, nullptr, 5, nullptr, 0);

    WiFi.mode(WIFI_STA);
    WiFi.setAutoReconnect(true);
    WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
    s_last_wifi_attempt = millis();
    drawIdle();
}

void loop()
{
    M5.update();
    updateInput();

    if (WiFi.status() != WL_CONNECTED && millis() - s_last_wifi_attempt > 10000) {
        WiFi.disconnect();
        WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
        s_last_wifi_attempt = millis();
    }
    if (WiFi.status() == WL_CONNECTED && !s_time_configured) {
        configTime(8 * 3600, 0, "ntp.aliyun.com", "pool.ntp.org");
        s_time_configured = true;
    }

    AppEvent event;
    while (xQueueReceive(s_app_events, &event, 0) == pdTRUE) {
        handleAppEvent(event);
    }

    static unsigned long last_record_draw = 0;
    if (s_state == State::Recording && millis() - last_record_draw >= 100) {
        drawRecording();
        last_record_draw = millis();
    }
    delay(5);
}
