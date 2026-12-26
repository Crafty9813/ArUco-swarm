// Simplest flocking robot control using ultrasonic sensor and diff drive

const int ENA = 5; // left motor speed (PWM)
const int IN1 = 7;
const int IN2 = 8;
const int ENB = 6; // right motor speed (PWM)
const int IN3 = 9;
const int IN4 = 10;
const int TRIG = 12;
const int ECHO = 11;

const float TARGET_CM = 20;
const float DEADBAND_CM = 3;
const float MAX_CM = 60;
const float KP = 6;

const int MIN_PWM = 90;
const int MAX_PWM = 200;
const int TURN_PWM = 110;

const int LEFT_SIGN = 1;
const int RIGHT_SIGN = 1;

const unsigned long PING_MS = 50;
const unsigned long ECHO_TIMEOUT_US = 30000;
const int MISSES_BEFORE_SEARCH = 4;
const unsigned long SWEEP_MS = 300;
const int MAX_SWEEPS = 6;

enum State { WAITING, FOLLOWING, SEARCHING };
State state = WAITING;

int misses = 0;
int searchDir = 1; // 1 = right, -1 = left
int sweepCount = 0;
unsigned long sweepStart = 0;
unsigned long sweepLength = 0;
unsigned long lastPing = 0;

void setMotor(int en, int inA, int inB, int speed) {
  speed = constrain(speed, -255, 255);
  digitalWrite(inA, speed > 0 ? HIGH : LOW);
  digitalWrite(inB, speed < 0 ? HIGH : LOW);
  analogWrite(en, abs(speed));
}

void drive(int left, int right) {
  setMotor(ENA, IN1, IN2, left * LEFT_SIGN);
  setMotor(ENB, IN3, IN4, right * RIGHT_SIGN);
}

float readDistance() {
  digitalWrite(TRIG, LOW);
  delayMicroseconds(2);
  digitalWrite(TRIG, HIGH);
  delayMicroseconds(10);
  digitalWrite(TRIG, LOW);

  unsigned long us = pulseIn(ECHO, HIGH, ECHO_TIMEOUT_US);
  float cm = us * 0.0343 / 2;
  return (us == 0 || cm > MAX_CM) ? -1 : cm;
}

void follow(float cm) {
  float error = cm - TARGET_CM;
  if (fabs(error) <= DEADBAND_CM) {
    drive(0, 0);
    return;
  }
  int speed = constrain((int)(KP * fabs(error)), MIN_PWM, MAX_PWM);
  if (error < 0) speed = -speed;
  drive(speed, speed);
}

void startSearch() {
  state = SEARCHING;
  sweepCount = 0;
  sweepLength = SWEEP_MS;
  sweepStart = millis();
}

void search() {
  if (millis() - sweepStart >= sweepLength) {
    sweepCount++;
    if (sweepCount >= MAX_SWEEPS) {
      drive(0, 0);
      state = WAITING;
      return;
    }
    searchDir = -searchDir;
    sweepLength = SWEEP_MS * (2 * sweepCount + 1);
    sweepStart = millis();
  }
  drive(searchDir * TURN_PWM, -searchDir * TURN_PWM);
}

void setup() {
  pinMode(ENA, OUTPUT);
  pinMode(IN1, OUTPUT);
  pinMode(IN2, OUTPUT);
  pinMode(ENB, OUTPUT);
  pinMode(IN3, OUTPUT);
  pinMode(IN4, OUTPUT);
  pinMode(TRIG, OUTPUT);
  pinMode(ECHO, INPUT);
  drive(0, 0);
  Serial.begin(9600);
  delay(2000);
}

void loop() {
  if (millis() - lastPing < PING_MS) return;
  lastPing = millis();

  float cm = readDistance();
  Serial.println(cm);

  if (cm > 0) {
    misses = 0;
    state = FOLLOWING;
    follow(cm);
  } else if (state == FOLLOWING) {
    drive(0, 0);
    if (++misses >= MISSES_BEFORE_SEARCH) startSearch();
  } else if (state == SEARCHING) {
    search();
  }
}
