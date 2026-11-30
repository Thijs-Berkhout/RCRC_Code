// https://gist.github.com/careyi3/02a57dfd3a62a96d46171489c83488bd
// https://www.youtube.com/watch?v=RZW1PsfgVEI
// https://controllerstech.com/arduino-pwm-analogwrite-tutorial/
// https://forum.arduino.cc/t/giga-crashes-on-sdram-array-access/1313353/6

#include "SDRAM.h"                                               // To access 8 MB of SDRAM external to the processor 
#include <Arduino_USBHostMbed5.h>
#include <DigitalOut.h>
#include <FATFileSystem.h>

USBHostMSD msd;
mbed::FATFileSystem usb("usb");
mbed::DigitalOut otg(PB_8, 1);

const int INPUT_PIN_UC1  = A0;
const int INPUT_PIN_UC2  = A1;
const int OUTPUT_PIN_US = 5;

const int readResolution = 12;                                   // Set the ADC resolution to 2^(resolution)
const int writeResolution = 12;

float proportional = 0.0;                                        // Set initial proportional value to zero
float integral = 0.0;                                            // Set initial integral value to zero 
float derivative = 0.0;                                          // Set initial derivative value to zero 
float previousControllerError = 0;                               // Set initial previous error value to zero                   
const float kp = 0.80;                                           // Set proportional controller parameter 
const float ki = 0.25;                                           // Set integral controller parameter
const float kd = 0.0;                                            // Set derivative controller parameter

int dt;                                                          // Time difference between consecutive inputs 
int last_time = 0;                                               // Time of the previous input reading, initial value zero 
int US_input = 0;                                                // Set the initial input signal to zero    
uint16_t UC1_actual;
uint16_t UC2_actual = 1;                                         // Set the initial output control signal to some nonzero value to enter the while loop during setup
uint16_t UC2_setpoint = 0;                                       // Set the initial set point of UC2 to zero 

uint16_t usdelay = 1979;                                         // Set the sample period of the measurements in microseconds
uint16_t stateHoldingTime = 5000;                               // Set the number of samples in a state holding
uint16_t stateHolding = 2;                                       // Set the number of state holdings;   
unsigned long memoryLength = stateHolding * stateHoldingTime * 5;// Set the number of measurements in a testrun
unsigned long i;                                                 // Index of memoryLength
int c;                                                           // Index of the stateHolding

uint16_t* bigArray = nullptr;                                    //

/*********************************************************************************/
void setup()                                                     // One-time initialization code
{
  SDRAM.begin();
  delay(500);
  bigArray = (uint16_t*)SDRAM.malloc( memoryLength );            // If needed, 7 * 1024 * 1024 datapoint can be stored

// Set the ADC resolution
  analogReadResolution(readResolution); 
  analogWriteResolution(writeResolution);

// Initialize serial communications
  Serial.begin(115200);
  while (!Serial){};

  setInitialState( 0 );
  randomSeed(39);                                                // Set a seed for the random input/reference signal. This seed has no effect in case of a cyclic input/ reference signal
  for (c = 0; c < stateHolding; c ++ ) {
    setRandomInput();                                            // Uncomment this line to select a random input/reference signal
//    setCyclicInput(c);                                           // Uncomment this line to select a cyclic input reference signal
  }
  writeMeasurements();

}                                                                // End of setup()

/******************************************************************************/
void loop() {  
}                                                                // End of Loop

void setInitialState(uint16_t US_input) {

  Serial.println("Start setting the initial state to: " + String(US_input) );
  for (int j=0; j < 2000; j++) {                                 // For loop to ensure the initial state recurred several times to manage glitches in the measurements

    int error = 3;                                               // Any number that enforces to enter the while loop
    while ( abs(error) > 2 ) {                                   // While loop that steers the output to the initial state before the analysis starts
      error = UC2_actual - US_input;
      analogWrite(OUTPUT_PIN_US, US_input);
      UC2_actual = map(
        analogRead(
          INPUT_PIN_UC2
        ), 
          0, pow(2, readResolution)-1,                           // By default, an Arduino input ranges over 0-1023 bits 
          0, pow(2, writeResolution)-1                           // By default, an Arduino output ranges over 0-255 bits
      );
      delayMicroseconds(usdelay);
      Serial.print("The current state is: ");                    // The state derivatives are not printed, but managed by the for loop!
      Serial.println(UC2_actual);
    }
  }
}

void setRandomInput() {
  float proportional = 0.0;                                    // Set initial proportional value to zero
  float integral = 0.0;                                        // Set initial integral value to zero 
  float derivative = 0.0;                                      // Set initial derivative value to zero 
  float previousControllerError = 0;                           // Set initial previous error value to zero 
  storeMeasurements( random(819, 3176) );                      // Select a random number between 819 and 3176 which is equivalent to 1-4 Volt when readResolution/ writeResolution = 12 
}

void setCyclicInput(int highLow) {
  storeMeasurements( 819 + (2457 * ((highLow + 1) % 2)) );       // Set the lower voltage to 819 and the upper voltage to 2457+819 
}

void storeMeasurements(uint16_t UC2_setpoint) {
  last_time = micros();
  delayMicroseconds(usdelay);

  for(i = stateHoldingTime * c * 5 ; i < min(stateHoldingTime * (c+1) * 5, memoryLength); i+=5) { 

    int now = micros();
    dt = now - last_time;
    last_time = now;

    UC1_actual = map(
      analogRead(
        INPUT_PIN_UC1
      ), 
      0, readResolution,                                         //By default, an Arduino input ranges over 0-1023 bits 
      0, writeResolution                                         //By default, an Arduino output ranges over 0-255 bits
    );
    UC2_actual = map(
      analogRead(
        INPUT_PIN_UC2
      ), 
    0, readResolution,                                           //By default, an Arduino input ranges over 0-1023 bits 
    0, writeResolution                                           //By default, an Arduino output ranges over 0-255 bits
    );    

    int controllerError =  UC2_setpoint - UC2_actual;            // Error for the PID controller
    US_input = pidController(controllerError);                   // Uncomment this line to activate feedback (pid) control
//    US_input = dummyController(UC2_setpoint);                    // Uncomment this line to activate feedforward control

    bigArray[i  ] = dt;
    bigArray[i+1] = US_input; 
    bigArray[i+2] = UC1_actual;
    bigArray[i+3] = UC2_setpoint;
    bigArray[i+4] = UC2_actual;
    analogWrite(OUTPUT_PIN_US, US_input);

    delayMicroseconds(usdelay);             
    }                                                            // End loop over reads  
  }

void writeMeasurements() {
  pinMode(PA_15, OUTPUT);                                        //enable the USB-A port
  digitalWrite(PA_15, HIGH);

  while (!Serial) {};
  
  msd.connect();
  while (!msd.connect()) {
    delay(1000);
  }

  Serial.println("Mounting USB device...");
  int err =  usb.mount(&msd);
  if (err) {
    Serial.print("Error mounting USB device ");
    Serial.println(err);
    while (1) {};
  }

  Serial.print("read done ");
  mbed::fs_file_t file;
  struct dirent *ent;
  int dirIndex = 0;
  int res = 0;
  Serial.println("Open /usb/test.txt");                       // Set the file name here
  FILE *f = fopen("/usb/test.txt", "w+");

  fflush(stdout);
  err = fprintf(                                                 // Define the headers in the file
    f, "%s %s %s %s %s\n", 
    "DT__", 
    "USRC", 
    "Y_C1", 
    "Y_rf", 
    "Y_C2" 
    );
 
  if (err < 0) {
    Serial.println("Fail 1 :(");
    error("error: %s (%d)\n", strerror(errno), -errno);
  } 

  for(i=0; i<memoryLength; i+=5) {                               // Dump the data to screen, just to show that computer is working 
    Serial.print(i/5);
    Serial.print(' '); 
    Serial.print(bigArray[i  ]);
    Serial.print(' '); 
    Serial.print(bigArray[i+1]);
    Serial.print(' '); 
    Serial.print(bigArray[i+2]);
    Serial.print(' ');
    Serial.print(bigArray[i+3]);
    Serial.print(' '); 
    Serial.println(bigArray[i+4]);
    delayMicroseconds(usdelay);

    fflush(stdout);
    err = fprintf(                                               // Write the data to the file
      f, "%d %d %d %d %d\n", 
      bigArray[i], 
      bigArray[i+1], 
      bigArray[i+2], 
      bigArray[i+3], 
      bigArray[i+4] 
      );

    if (err < 0) {
      Serial.println("Fail 2 :(");
      error("error: %s (%d)\n", strerror(errno), -errno);
    }

  }                                                              // End loop Serial writesfor (i=0; i<memoryLength; i+=5)

  Serial.println("File closing");
  fflush(stdout);
  err = fclose(f);

  if (err < 0) {
    Serial.print("fclose error:");
    Serial.print(strerror(errno));
    Serial.print(" (");
    Serial.print(-errno);
    Serial.print(")");

  } else {
    Serial.println("File closed");
  }

}

int pidController(float controllerError) {
  proportional = controllerError;
  integral += controllerError * dt / 1000000;
  derivative = (controllerError - previousControllerError) / dt * 1000000;
  previousControllerError = controllerError;
  US_input = int( (kp * proportional) + (ki * integral) + (kd * derivative) );
  
  if (US_input < 0) {
    US_input = 0;
    integral -= controllerError * dt /1000000;
  }
  
  if (US_input > 4095) {
    US_input = 4095;
    integral -= controllerError * dt /1000000;
  }
   
  return US_input;
}

uint16_t dummyController(uint16_t UC2_setpoint) {
  return UC2_setpoint;  
} 
