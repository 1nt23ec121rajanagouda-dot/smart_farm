// ESP32 Arduino telemetry adapter. Include only after backing up rover firmware.
// Call begin() after WiFi configuration. Call enqueue() with an actual stationary
// measurement encoded to the documented contract. tick() runs in a separate task
// from the motor watchdog because HTTP can block. Never call it from a motor ISR.
#pragma once
#include <Arduino.h>
#include <HTTPClient.h>
#include <LittleFS.h>
#include <WiFi.h>

class Telemetry {
  String base, credential;
  unsigned long lastSend = 0, lastBeat = 0, delayMs = 1000;
  const char* pending = "/telemetry.json";
  int post(const char* path, const String& body) {
    HTTPClient http;
    if (!http.begin(base + path)) return -1;
    http.setConnectTimeout(1200);
    http.setTimeout(1800);
    http.addHeader("Content-Type", "application/json");
    http.addHeader("X-API-Key", credential);
    int status = http.POST(body);
    http.end();
    return status;
  }
public:
  bool begin(const String& apiBase, const String& roverKey) {
    base = apiBase; credential = roverKey;
    return LittleFS.begin(false);
  }
  // Single durable slot with backpressure. Caller pauses acquisition if occupied.
  // Use one telemetry task for both enqueue and tick.
  bool enqueue(const String& sampleJson) {
    if (LittleFS.exists(pending) || sampleJson.length() > 4096) return false;
    File f = LittleFS.open("/telemetry.tmp", "w");
    if (!f) return false;
    bool complete = f.print(sampleJson) == sampleJson.length();
    f.close();
    return complete && LittleFS.rename("/telemetry.tmp", pending);
  }
  void tick(const String& measuredHeartbeatJson) {
    if (WiFi.status() != WL_CONNECTED) return;
    unsigned long t = millis();
    if (t - lastBeat >= 10000) {
      lastBeat = t;
      post("/rover/heartbeat", measuredHeartbeatJson);
    }
    if (t - lastSend < delayMs || !LittleFS.exists(pending)) return;
    lastSend = t;
    File f = LittleFS.open(pending, "r");
    if (!f) return;
    String body = f.readString(); f.close();
    int status = post("/samples", body);
    if (status == 201 || status == 409) {
      LittleFS.remove(pending); delayMs = 1000;
    } else {
      delayMs = min(60000UL, delayMs * 2);
    }
  }
};
