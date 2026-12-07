# ESP32 and rover integration

## Current hardware boundary

The transport contract is exercised with software requests. Physical sensor response, GPS accuracy, power regulation, motor behavior, sensor saturation and reliable radio coverage still need bench/field measurements. The telemetry header is an integration example. It has not been compiled against a specific ESP32 board package or flashed to a device.

Existing chassis: four TT geared motors, four-wheel drive, ESP32, L298N and MT3608. Planned components include AS7265x, NEO-6M-class GPS, regulated supply and battery, optical shield, fixed-distance sensor mount, and dark/white references. Record real purchase prices and currents when available.

## Network and credential setup

1. Back up the current rover source, flash configuration and pin mapping. Keep the existing movement control firmware operational.
2. Connect the laptop and ESP32 to a protected local network. An ESP32 in AP+STA mode can retain its control AP while associating with the telemetry network. Use the laptop address reachable from the ESP32.
3. Set FARM_BIND to the laptop's LAN interface address or 0.0.0.0, then start the API. Limit firewall access to the test network and intended devices.
4. Provision FARM_ROVER_KEY on the laptop and ESP32. By default a private key is created in data/.rover_key. Keep the administrator key on the laptop. Initial HTTP transport is for a protected local network. Remote deployments require TLS and an authenticated gateway, including protection for read endpoints.
5. Construct the adapter with base URL `http://LAPTOP_LAN_IP:8000/api/v1`. Call begin after Wi-Fi initialization. Invoke enqueue and tick from one telemetry task isolated from the movement watchdog.

## Acquisition and calibration

Use string channel keys in nm: 410, 435, 460, 485, 510, 535, 560, 585, 610, 645, 680, 705, 730, 760, 810, 860, 900, 940. Capture a stationary plant under consistent illumination, geometry and integration settings. Record actual gain, integration time and averaged frame count. Use a persistent unique sample ID and a timezone-aware timestamp. Have a human assign plant and zone IDs. GPS precision alone cannot resolve closely spaced plants.

Register dark and white arrays via POST /api/v1/calibrations with the admin header. The calibration ID must match sensor ID, gain and integration time. White must exceed dark on every channel. Calibrated fractional reflectance equals (sample − dark)/(white − dark). Out-of-reference samples need reacquisition or calibration review. The prototype treats the 16-bit endpoint 65535 as saturated; characterize the actual optical/electronic limit for the chosen exposure on the bench.

Include latitude and longitude in decimal degrees for a valid fix. Set gps_fix=false on failure. The backend clears invalid location information while retaining the spectral sample. Batch averaging and timing remain device responsibilities.

## Transmission

The example JSON in ../firmware/example.json is illustrative. Set a real timestamp, identifier and measured data before field use. To test the interface with that example, point the backend at a disposable FARM_DATA directory.

```sh
curl -X POST "http://LAPTOP_LAN_IP:8000/api/v1/samples" \
  -H "Content-Type: application/json" -H "X-API-Key: $FARM_ROVER_KEY" \
  --data-binary @firmware/example.json
```

Every 10 seconds POST /api/v1/rover/heartbeat with rover_id, firmware_version, sensor_status, gps_status and an optional measured battery_voltage. The dashboard marks heartbeats older than 30 seconds offline. A recent sample and a current heartbeat are distinct observations.

The LittleFS module stages one complete JSON payload by rename and applies backpressure until acknowledgement. Use a unique ID per physical acquisition and reuse that ID on retry. A 201 confirms storage; a 409 for replay confirms that the ID already exists. Network failures use bounded exponential backoff. Retain rejected 401/422 payloads for operator diagnosis. A larger deployment can extend the queue after measuring storage endurance and required offline durations.

## Movement contract

Preserve IN1/IN2/IN3/IN4 on GPIO 25/26/27/14. The existing manual AP is WiFi_RC_Car-7630 at http://192.168.4.1. Default speed is 150/255, command repeat is 200 ms, and loss-of-command stop timeout is 700 ms. The contract preserves eight directions, stop and speed adjustment. Telemetry has no motion endpoint. Dashboard motor controls stay disabled pending authenticated and safe physical integration. Verify the communication-loss stop independently on the actual rover before field use.
