#include <WiFi.h>
#include <WiFiUdp.h>

const char* WIFI_SSID = "your-wifi";
const char* WIFI_PASS = "your-password";
const int PORT = 4210;

const int ENA = 25;   // left motor
const int IN1 = 26;
const int IN2 = 27;
const int ENB = 33;   // right motor
const int IN3 = 18;
const int IN4 = 19;

const int LEFT_SIGN = 1;
const int RIGHT_SIGN = 1;

const int MIN_PWM = 90;
const int MAX_PWM = 200;
const unsigned long TIMEOUT_MS = 400;

WiFiUDP udp;
unsigned long lastCommand = 0;
bool wasConnected = false;

void setMotor(int en, int inA, int inB, int percent) {
  percent = constrain(percent, -100, 100);
  int pwm = percent == 0 ? 0 : map(abs(percent), 1, 100, MIN_PWM, MAX_PWM);
  digitalWrite(inA, percent > 0 ? HIGH : LOW);
  digitalWrite(inB, percent < 0 ? HIGH : LOW);
  analogWrite(en, pwm);
}

void drive(int left, int right) {
  setMotor(ENA, IN1, IN2, left * LEFT_SIGN);
  setMotor(ENB, IN3, IN4, right * RIGHT_SIGN);
}

void setup() {
  pinMode(ENA, OUTPUT);
  pinMode(IN1, OUTPUT);
  pinMode(IN2, OUTPUT);
  pinMode(ENB, OUTPUT);
  pinMode(IN3, OUTPUT);
  pinMode(IN4, OUTPUT);
  drive(0, 0);

  Serial.begin(115200);
  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
}

void loop() {
  bool connected = WiFi.status() == WL_CONNECTED;
  if (connected && !wasConnected) {
    udp.begin(PORT);
    Serial.print("IP: ");
    Serial.println(WiFi.localIP());
  }
  wasConnected = connected;

  // only the newest packet matters
  char buf[32];
  int left, right;
  bool got = false;
  while (connected && udp.parsePacket() > 0) {
    int n = udp.read(buf, sizeof(buf) - 1);
    if (n <= 0) continue;
    buf[n] = '\0';
    int l, r;
    if (sscanf(buf, "%d,%d", &l, &r) == 2) {
      left = l;
      right = r;
      got = true;
    }
  }

  if (got) {
    drive(left, right);
    lastCommand = millis();
  } else if (millis() - lastCommand > TIMEOUT_MS) {
    drive(0, 0);
  }
  delay(2);
}
