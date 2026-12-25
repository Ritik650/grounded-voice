# Daikin FTK-B and RK-B split air conditioner

Device: Daikin FTK-B air conditioner
Models: FTK09B, FTK12B, FTK18B, FTK24B, FTX09B, FTX12B, FTX18B, FTX24B, RK09B, RK12B, RK18B, RK24B
Source: Daikin service manual SM-23-006, https://daikincomfort.com/docs/default-source/daikin-oterra-wall-mount---cooling-only/sm-23-006-ftk-b_ftx-b.pdf

Facts restated from the manufacturer's service manual. For trained technicians: switch the power off before touching any connector.

## A1: Indoor PCB error

Meaning: The indoor unit's own circuit check has failed on the Daikin air conditioner.
Causes: Defective indoor display PCB; defective indoor control PCB; stuck on/off switch
Steps:
1. Turn off the power supply and press the on/off switch on the indoor unit to see whether it moves freely.
2. If the switch is stuck, remove the casing and press it again. If it still sticks, replace the indoor display PCB.
3. Turn the power on. If the error comes back, turn the power off and replace the indoor display PCB.
4. Turn the power on again. If the error still repeats, replace the indoor control PCB.
Parts: Indoor display PCB; Indoor control PCB

## A5: Freeze-up protection

Meaning: In cooling, the indoor heat exchanger fell below 0 degrees Celsius, so the unit stopped to prevent icing. In heating it means the heat exchanger went above 61 degrees.
Causes: Blocked indoor airflow; clogged indoor air filter; dust on the indoor heat exchanger; defective indoor heat exchanger thermistor; defective indoor control PCB
Steps:
1. Check that air leaving the indoor unit is not being drawn straight back in, and clear the air passage.
2. Check the indoor air filter and clean it if it is dirty.
3. Check the indoor heat exchanger for dust and clean it if needed.
4. Measure the indoor heat exchanger thermistor against its resistance chart. Replace the indoor heat exchanger thermistor if it does not match.
5. If everything checks out, replace the indoor control PCB.
Parts: Indoor heat exchanger thermistor; Indoor control PCB

## A6: Indoor fan motor abnormality

Meaning: The indoor fan motor is turning at less than half of its maximum speed when it should be faster.
Causes: Shorted indoor fan motor winding; broken motor lead wire; faulty indoor control PCB
Steps:
1. Turn off the power supply and rotate the indoor fan by hand. If it does not turn, replace the indoor fan motor.
2. Check the fan motor connector and reconnect it if it is loose.
3. Replace the indoor control PCB and turn on the power.
4. If the error repeats, replace the indoor fan motor.
Parts: Indoor fan motor; Indoor control PCB

## C4: Indoor heat exchanger thermistor fault

Meaning: The indoor heat exchanger thermistor reads as a short circuit or an open circuit.
Causes: Disconnected thermistor connector; defective indoor heat exchanger thermistor; defective indoor control PCB
Steps:
1. Turn off the power and check the thermistor connector. Reconnect it if it is loose.
2. Measure the thermistor resistance. If it is out of range, replace the indoor heat exchanger thermistor as an assembly.
3. If the resistance is normal, replace the indoor control PCB.
Parts: Indoor heat exchanger thermistor; Indoor control PCB

## C9: Room temperature thermistor fault

Meaning: The room temperature thermistor in the indoor unit reads as a short circuit or an open circuit.
Causes: Disconnected thermistor connector; defective room temperature thermistor; defective indoor control PCB
Steps:
1. Turn off the power and check the thermistor connector. Reconnect it if it is loose.
2. Measure the thermistor resistance. If it is out of range, replace the room temperature thermistor as an assembly.
3. If the resistance is normal, replace the indoor control PCB.
Parts: Room temperature thermistor; Indoor control PCB

## E1: Outdoor PCB error

Meaning: The outdoor unit's microcomputer is not running in order, or it cannot see the zero-cross signal of the mains supply.
Causes: Defective outdoor main PCB; electrical noise; momentary voltage drop; momentary power failure
Steps:
1. Turn the power on and see whether the error returns. If it does, replace the outdoor main PCB.
2. If it does not return, check that the outdoor unit is grounded, and ground it if it is not.
3. If it is grounded, look for an outside source of electrical noise.
Parts: Outdoor main PCB

## E3: High pressure protection

Meaning: The high pressure switch opened, which happens at 4.15 megapascals. This check exists on the 18 and 24 class models.
Causes: Closed stop valve; disconnected connector S40; defective high pressure switch; broken high pressure switch harness; defective outdoor main PCB
Steps:
1. Check that the stop valve is open, and open it if it is closed.
2. Check that connector S40 on the outdoor PCB is seated properly.
3. Unplug S40 and measure between pins 1 and 2. If the resistance is nearly zero, replace the outdoor main PCB.
4. Otherwise unplug the two terminals of the high pressure switch and measure across the switch. If it is nearly zero, replace the high pressure switch harness.
5. If the switch itself is open circuit, replace the high pressure switch.
Parts: Outdoor main PCB; High pressure switch harness; High pressure switch

## E6: Compressor start-up error

Meaning: The compressor is locked and cannot start.
Causes: Closed stop valve; locked compressor; disconnected compressor harness
Steps:
1. Check that the stop valve is open, and open it if it is closed.
2. Check that the compressor harness is connected.
3. Turn the power off and on to restart the system.
4. If it stops without the compressor running, replace the compressor or the outdoor main PCB.
Parts: Compressor; Outdoor main PCB

## E7: Outdoor fan motor lock

Meaning: The outdoor fan did not start within about 30 to 60 seconds.
Causes: Disconnected outdoor fan motor; foreign matter stuck in the outdoor fan; defective outdoor fan motor; defective outdoor main PCB
Steps:
1. Turn off the power and check that the outdoor fan motor connector is plugged in. Reconnect it if it is loose.
2. Look for foreign matter in or around the outdoor fan and remove it.
3. Turn the power on and check that the fan rotates smoothly. If it does not, replace the outdoor fan motor.
4. Check the rotation pulse on the outdoor main PCB. If there is no pulse, replace the outdoor fan motor. If there is a pulse, replace the outdoor main PCB.
Parts: Outdoor fan motor; Outdoor main PCB

## E8: Input overcurrent

Meaning: The unit drew more than 10 to 15 amps, depending on the model, for 2.5 seconds while the compressor was running.
Causes: Outdoor temperature outside the operating range; defective compressor; defective power module; defective outdoor main PCB; short circuit
Steps:
1. Check the installation conditions and the outdoor temperature.
2. Start the unit and measure the input current. If it is below the stop level, replace the outdoor main PCB.
3. If the current is above the stop level, check the discharge pressure, then the compressor and the power module.
Parts: Outdoor main PCB; Compressor

## F3: Discharge pipe overheat

Meaning: The compressor discharge pipe of the air conditioner reached 110 degrees Celsius, so the compressor stopped.
Causes: Refrigerant shortage; defective discharge pipe thermistor; defective electronic expansion valve; defective stop valve; water in the refrigerant; defective outdoor main PCB
Steps:
1. Check the discharge pipe, outdoor heat exchanger and outdoor temperature thermistors. Replace the discharge pipe thermistor if it is defective.
2. Check the electronic expansion valve. Replace the electronic expansion valve or its coil if it is defective.
3. Check the refrigerant line for a refrigerant shortage, water, or a faulty stop valve.
4. If all of these are fine, replace the outdoor main PCB.
Parts: Discharge pipe thermistor; Electronic expansion valve; Outdoor main PCB

## U2: Supply voltage out of range

Meaning: The DC voltage in the outdoor unit is too low or too high. The compressor stops and restarts after a 3 minute standby.
Causes: Supply voltage out of specification; disconnected compressor harness; short circuit in the outdoor fan motor winding; defective outdoor main PCB; momentary power failure
Steps:
1. Measure the supply voltage. It must stay within 10 percent of the rated value; correct the power supply if it does not.
2. Check the compressor harness and reconnect it if it is loose.
3. Check that the outdoor fan rotates smoothly. If it does not, replace the outdoor fan motor and the outdoor main PCB.
4. Leave the power off for at least 30 seconds, then turn it on. If the system does not restart after a few tries, replace the outdoor main PCB.
Parts: Outdoor fan motor; Outdoor main PCB

## U4: Communication error between indoor and outdoor units

Meaning: The indoor unit is not receiving valid data from the outdoor unit.
Causes: Supply voltage out of specification; wrong or loose connecting wires; broken signal wire number 3; defective indoor control PCB; defective outdoor main PCB; short circuit in the fan motor winding
Steps:
1. Measure the supply voltage. It must stay within 10 percent of the rated value.
2. Turn off the power and compare the connecting wires with the wiring diagram. Correct any wrong or loose wire.
3. Check for a short circuit between wires 1, 2 and 3 on the indoor terminal strip.
4. Measure between wire 3 and wire 2. The voltage should fluctuate between 5 and 20 volts AC. If it does not, correct the connecting wires.
5. Replace the indoor control PCB and turn on the power. If the error is gone, the repair is complete.
6. If the error repeats, refit the original indoor PCB and replace the outdoor main PCB.
Parts: Indoor control PCB; Outdoor main PCB

## UA: Installation mismatch

Meaning: The indoor and outdoor units do not match, for example a single-room unit wired to a multi-room unit.
Causes: Wrong models interconnected; wrong connecting wires; wrong indoor control PCB fitted; wrong outdoor main PCB fitted
Steps:
1. Compare the connecting wires with the wiring diagram and correct them.
2. Check that the indoor and outdoor models are compatible.
3. Check the PCB part numbers of both units against the parts list, and change the PCB that does not match.
Parts: Indoor control PCB; Outdoor main PCB
