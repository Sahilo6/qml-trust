// Polarization bench firmware (Arduino Uno / Nano). UNTESTED ON HARDWARE: written against the datasheets,
// first bring-up should follow hardware/optical_bench/README.md step by step.
//
// Wiring
//   Servos 0..5 (waveplates) on D2..D7, servo 6 (analyzer) on D8. Servo power from an EXTERNAL 5 V >= 2 A
//   supply, NOT the Arduino 5 V pin; join the grounds.
//   Laser module signal pin on D9 (so the host can switch it off for dark readings).
//   BH1750 light sensor: VCC 3.3 V or 5 V (module dependent), GND, SDA -> A4, SCL -> A5, ADDR -> GND (0x23).
//
// Serial protocol, 115200 baud, one command per line, every reply ends with "\n":
//   P                    -> "BENCH 1 <n_servos>"
//   S d0 d1 ... d6       -> set all 7 servos to angles in degrees (0..180, decimals allowed) -> "OK"
//   L 0|1                -> laser off / on -> "OK"
//   M n                  -> n light readings (BH1750 high-res mode, ~180 ms each) -> "<mean> <std>"

#include <Servo.h>
#include <Wire.h>

const int N_SERVO = 7;
const int SERVO_PIN[N_SERVO] = {2, 3, 4, 5, 6, 7, 8};
const int LASER_PIN = 9;
const uint8_t BH1750_ADDR = 0x23;
// SG90 / MG90S pulse range; adjust after checking that 0 and 180 deg are really 180 deg apart
const int US_MIN = 500, US_MAX = 2500;

Servo servo[N_SERVO];

void bhWrite(uint8_t c) { Wire.beginTransmission(BH1750_ADDR); Wire.write(c); Wire.endTransmission(); }

long bhRead() {
  bhWrite(0x20);  // one-time high-resolution mode (1 lx), sensor powers down after
  delay(180);
  Wire.requestFrom(BH1750_ADDR, (uint8_t)2);
  if (Wire.available() < 2) return -1;
  long hi = Wire.read(), lo = Wire.read();
  return (hi << 8) | lo;  // raw counts, proportional to intensity (lux = counts / 1.2)
}

void setup() {
  Serial.begin(115200);
  Wire.begin();
  bhWrite(0x01);  // power on
  pinMode(LASER_PIN, OUTPUT);
  digitalWrite(LASER_PIN, HIGH);
  for (int i = 0; i < N_SERVO; i++) {
    servo[i].attach(SERVO_PIN[i], US_MIN, US_MAX);
    servo[i].writeMicroseconds(US_MIN);
  }
}

String line;

void handle(String s) {
  s.trim();
  if (s.length() == 0) return;
  char c = s.charAt(0);
  if (c == 'P') {
    Serial.print("BENCH 1 "); Serial.println(N_SERVO);
  } else if (c == 'S') {
    int idx = 1;
    for (int i = 0; i < N_SERVO; i++) {
      while (idx < (int)s.length() && s.charAt(idx) == ' ') idx++;
      int end = s.indexOf(' ', idx); if (end < 0) end = s.length();
      float deg = s.substring(idx, end).toFloat();
      deg = constrain(deg, 0.0, 180.0);
      servo[i].writeMicroseconds(US_MIN + (int)(deg / 180.0 * (US_MAX - US_MIN) + 0.5));
      idx = end;
    }
    Serial.println("OK");
  } else if (c == 'L') {
    digitalWrite(LASER_PIN, s.substring(1).toInt() ? HIGH : LOW);
    Serial.println("OK");
  } else if (c == 'M') {
    int n = max(1, (int)s.substring(1).toInt());
    double sum = 0, sum2 = 0;
    for (int i = 0; i < n; i++) { long v = bhRead(); sum += v; sum2 += (double)v * v; }
    double mean = sum / n, var = sum2 / n - mean * mean;
    Serial.print(mean, 2); Serial.print(' '); Serial.println(sqrt(var > 0 ? var : 0), 2);
  } else {
    Serial.println("ERR");
  }
}

void loop() {
  while (Serial.available()) {
    char ch = Serial.read();
    if (ch == '\n') { handle(line); line = ""; } else line += ch;
  }
}
