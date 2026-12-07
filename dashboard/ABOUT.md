### What is being tested

A power amplifier (PA) is most efficient near saturation, where it is also most nonlinear: gain compresses (AM/AM),
phase rotates with amplitude (AM/PM), and the response depends on past samples (memory effects). The result is
spectral regrowth into neighbouring channels (ACLR) and constellation error (EVM). Digital predistortion (DPD)
applies the inverse distortion in baseband so that the PA output becomes linear.

### Pipeline

1. **Data** - measured PA input/output I/Q from the open-source OpenDPD project (TU Delft, Apache-2.0):
   `APA_200MHz` (main: 3.5 GHz GaN Doherty, 41.2 dBm average output, P1dB 46.5 dBm, 200 MHz 256QAM LTE TM3.1a),
   `APA_200MHz_b` (second capture of the same PA), `DPA_200MHz` (different device and signal).
   The I/Q files are normalised, so dBm values are anchored to the published 41.2 dBm at nominal drive;
   physics PAs use the same anchor as an assumed scale.
2. **PA digital twin** - a small recurrent network (DGRU-24, ~2.9k parameters) learns the PA from measurements.
3. **Neural DPD** - a GRU/DGRU predistorter is trained *end-to-end through the frozen twin*:
   minimise |PA(DPD(x)) - x|^2, with a hard DAC full-scale clip between DPD and PA.
4. **Classical baseline** - generalised memory polynomial (GMP), least squares, indirect learning architecture with
   up to 3 ILA iterations.
5. **Scoring** - never on the model a DPD was trained through:
   * measured PAs: an independent **eval-twin** (different architecture GRU-40, different seed);
   * physics PAs (`PHY-*`): the **exact** Wiener-Hammerstein model (Rapp AM/AM + Saleh AM/PM + FIR memory) -
     true ground truth, which also validates that twin-based training transfers to the real device.
     `PHY-GaN-Trap` adds a GaN charge-trapping state (fast capture, ~33-sample release) that lowers gain after
     high-power bursts: long-term memory that a short memory polynomial cannot represent.
6. **Metrics** - ACLR (worst side, one 40 MHz channel next to the 200 MHz block, relative to the strongest
   carrier), NMSE, in-band EVM, and a **demodulated 256QAM EVM** from a 5 x 40 MHz OFDM probe waveform with the same
   sample rate and carrier plan as the measured signal. EVM (shown in dB = 20 log10 EVM_rms) is computed after per-subcarrier equalisation
   (channel estimate smoothed over ~6 MHz), as a receiver would, so linear frequency response is not counted.

### Caveats (read before quoting numbers)

* Measured-PA results are graded on a learned eval-twin, not on hardware. The capture's own measurement noise caps any
  twin at about -46 dBc (adjacent channel) and -44 dB (in-band), and the twin used here is within about 1 dB of that
  (E06). ACLR better than about -45 dBc on the measured PA is therefore at the resolution floor; the dataset authors
  measured -59.9 dBc on hardware with a neural DPD. Physics PAs have no floor.
* Key comparisons were repeated over 3 seeds (E02b); elsewhere, differences below about 1 dB should not be over-read.
* The twins were trained at one drive level. Lower drive is inside the learned amplitude range; higher drive would
  be extrapolation, so the measured-PA sweep stops at nominal drive. The physics PAs cover overdrive.
* DAC full scale is set to the largest measured input amplitude. At nominal drive a few peaks need more input than
  that, so the DPD cannot fully correct them - which is also what happens on real hardware.
* On polynomial-like PAs (APA_200MHz, PHY-GaN) a well-tuned GMP ties or beats the neural DPD. The neural
  advantage appears with long-term memory (PHY-GaN-Trap) and when re-using a model on a similar PA.
* EVM is relative to the clean transmitted waveform (the probe itself has ~1 % EVM against ideal QAM from PAPR
  reduction). The 3.5 % / -45 dBc lines are 3GPP base-station limits used as a reference, not a compliance test.
