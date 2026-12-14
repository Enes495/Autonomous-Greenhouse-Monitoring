#include <HardwareSerial.h>
#include "BluetoothSerial.h"

// Original hardware settings and command protocol; see docs/RELEASE_NOTES.md.
#define RXD2 16
#define TXD2 17
#define BAUD 4800
#define USE_DIR_CTRL false
const int PIN_DE_RE = 4;
HardwareSerial rs485(2);
BluetoothSerial SerialBT;

uint16_t crc16_modbus(const uint8_t* d, size_t n) {
  uint16_t crc = 0xFFFF;
  for (size_t i = 0; i < n; i++) {
    crc ^= d[i];
    for (int b = 0; b < 8; b++)
      crc = (crc & 1) ? (crc >> 1) ^ 0xA001 : (crc >> 1);
  }
  return crc;
}

void dirTX() {
#if USE_DIR_CTRL
  digitalWrite(PIN_DE_RE, HIGH);
#endif
}
void dirRX() {
#if USE_DIR_CTRL
  digitalWrite(PIN_DE_RE, LOW);
#endif
}
void clearInput() { while (rs485.available()) rs485.read(); }

bool readBlock(uint8_t id, uint16_t startReg, uint16_t qty, uint16_t* out) {
  uint8_t req[8] = {id, 0x03, (uint8_t)(startReg >> 8), (uint8_t)startReg,
                    (uint8_t)(qty >> 8), (uint8_t)qty, 0, 0};
  uint16_t c = crc16_modbus(req, 6);
  req[6] = c & 0xFF; req[7] = c >> 8;
  clearInput();
  dirTX();
  rs485.write(req, 8);
  rs485.flush();
  delay(5);
  dirRX();
  uint8_t rx[64]; size_t n = 0;
  uint32_t t0 = millis();
  const uint32_t TMO = 1500;
  while (millis() - t0 < TMO && n < 3)
    if (rs485.available()) rx[n++] = rs485.read();
  if (n < 3) return false;
  int s = -1;
  for (size_t i = 0; i + 2 <= n; i++)
    if (rx[i] == id && rx[i + 1] == 0x03) { s = i; break; }
  while (s < 0 && millis() - t0 < TMO && n < sizeof(rx)) {
    if (rs485.available()) {
      rx[n] = rs485.read();
      if (n >= 1 && rx[n - 1] == id && rx[n] == 0x03) s = n - 1;
      n++;
    }
  }
  if (s < 0 || (size_t)(s + 3) > sizeof(rx)) return false;
  while (n < (size_t)(s + 3) && millis() - t0 < TMO)
    if (rs485.available()) rx[n++] = rs485.read();
  if (n < (size_t)(s + 3)) return false;
  uint8_t bc = rx[s + 2];
  size_t need = s + 3 + bc + 2;
  // Reject malformed or incomplete register responses rather than returning zero-filled data.
  if (bc != qty * 2 || need > sizeof(rx)) return false;
  while (n < need && millis() - t0 < TMO)
    if (rs485.available()) rx[n++] = rs485.read();
  if (n < need) return false;
  uint16_t rxcrc = ((uint16_t)rx[need - 1] << 8) | rx[need - 2];
  uint16_t calcc = crc16_modbus(&rx[s], 3 + bc);
  if (rxcrc != calcc) return false;
  for (size_t i = 0; i < qty; i++)
    out[i] = ((uint16_t)rx[s + 3 + 2 * i] << 8) | rx[s + 3 + 2 * i + 1];
  return true;
}

// Legacy scaling intentionally retained; validate against the exact sensor datasheet.
float scale10or100(uint16_t x) { return (x > 1000) ? x / 100.0f : x / 10.0f; }

String readSensor(uint8_t slaveID) {
  uint16_t regs[7] = {0};
  bool ok = readBlock(slaveID, 0x0000, 7, regs);
  String msg = "Sensor " + String(slaveID) + " -> ";
  if (!ok) {
    msg += "Read ERR;";
  } else {
    msg += "Moisture:" + String(scale10or100(regs[0]), 2) + " %; ";
    msg += "Temp:" + String(scale10or100(regs[1]), 2) + " C; ";
    msg += "EC:" + String(regs[2]) + " uS/cm; ";
    msg += "pH:" + String(scale10or100(regs[3]), 2) + "; ";
    msg += "N:" + String(regs[4]) + " mg/kg; ";
    msg += "P:" + String(regs[5]) + " mg/kg; ";
    msg += "K:" + String(regs[6]) + " mg/kg;";
  }
  return msg;
}

void setup() {
  Serial.begin(115200);
  rs485.begin(BAUD, SERIAL_8N1, RXD2, TXD2);
#if USE_DIR_CTRL
  pinMode(PIN_DE_RE, OUTPUT);
  dirRX();
#endif
  SerialBT.begin("ESP32-Soil");
  Serial.println(F("ESP32 RS485 3-sensor NPK + Bluetooth ready"));
}

void loop() {
  if (SerialBT.available()) {
    String cmd = SerialBT.readStringUntil('\n');
    cmd.trim(); cmd.toUpperCase();
    if (cmd == "PING") { SerialBT.println("PONG"); return; }
    if (cmd == "ID?") { SerialBT.println("ESP32-Soil-Multi"); return; }
    if (cmd == "SOIL") {
      String all;
      for (uint8_t id = 1; id <= 3; id++) {
        String data = readSensor(id);
        Serial.println(data);
        all += data + " | ";
        delay(250);
      }
      SerialBT.println(all);
      return;
    }
    SerialBT.println("ERR:UNKNOWN_CMD");
  }
}
