/*
 * TinyACL v3.0 — INA219 High-Precision External Energy Meter on NUCLEO-H7A3ZI-Q
 *
 * Set TINYACL_H7_INA219_METER_MODE to 1 to run H7A3ZI-Q as a dedicated zero-contamination
 * INA219 power/energy logger for NUCLEO-F412ZG Phase P3 E7 measurements.
 * Set to 0 to restore normal TinyACL H7A3 benchmark mode.
 *
 * Wiring (ST UM2408 NUCLEO-H7A3ZI-Q Arduino Zio headers):
 *   H7A3 3V3          --> INA219 Vcc
 *   H7A3 GND          --> INA219 Gnd (and shared GND with F412ZG!)
 *   H7A3 D15 (PB8)    --> INA219 Scl (100 kHz open-drain Soft-I2C, onboard 10k pull-up)
 *   H7A3 D14 (PB9)    --> INA219 Sda
 *   H7A3 D10 (PD14)   <-- F412ZG D10 (PD14) hardware window trigger (HIGH = integrate)
 *   F412ZG JP5 (IDD)  --> Remove jumper; 3.3V supply pin to INA219 Vin+, MCU side to Vin-
 */
#ifndef INA219_METER_H7_H
#define INA219_METER_H7_H

#ifndef TINYACL_H7_INA219_METER_MODE
#define TINYACL_H7_INA219_METER_MODE 1
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Blocking entry point: initializes INA219 (0x40, R_shunt=0.100 Ohm, +-40mV PGA, 8-avg),
 * verifies live readings, and automatically integrates all 7 E7 windows triggered by PD14. */
void ina219_h7_meter_run_forever(void);

#ifdef __cplusplus
}
#endif

#endif /* INA219_METER_H7_H */
