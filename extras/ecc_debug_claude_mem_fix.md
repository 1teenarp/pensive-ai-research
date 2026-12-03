# pensive: Memory Error Investigation & Build Notes

Oct 9, 2026 · @Praneet

## Summary

**pensive now runs clean: zero corrected memory errors through 9+ hours of uptime and continuous agentic inference, with memory at DDR4-2933 instead of 3200.** Between Oct 4 and Oct 8, 2026 the server logged more than 22,000 corrected ECC errors and no uncorrectable ones.

Three separate problems stacked on top of each other:

1. **Overheating DIMMs.** The CPU cooler blew the EPYC's exhaust straight onto the top memory bank (slots E–H), which hit 90–98°C. Fixed with BMC fan control and top exhaust fans; DIMMs now sit at 47–64°C. Heat turned out not to be the source of the errors.
2. **A bad, mismatched DIMM.** One Samsung stick among six Microns produced about one error per second wherever it was installed. Removed.
3. **A used EPYC 7663 with a marginal memory controller.** Known-good DIMMs logged errors in slots A, B and others, so the fault followed the CPU side, not the sticks. A correctly torqued reseat cut the rate about 10–15×, and dropping memory to 2933 MT/s removed the rest.

A new EPYC 7663 (Anand International, via Newegg) is on order as a spare and as the final A/B test. Inference speed showed no measurable loss at 2933, so the downclock is a cheap, acceptable fix for now.

## The build

| Part | Detail |
| --- | --- |
| CPU | AMD EPYC 7663 (Milan, 56 cores, 240W, 8 CCDs), used from eBay; new 7663 on order |
| Board | ASRock Rack ROMED8-2T/BCM rev 3.01, new from Newegg; SP3 socket, 8 DIMM slots (1 per channel), 7 PCIe 4.0 x16 |
| Memory | Micron 144ASQ16G72PSZ-3G2E3, 128GB 8-rank 3DS DDR4-3200 RDIMM × 6 (768GB); now running at 2933 |
| GPUs | 2 × NVIDIA RTX PRO 5000 72GB (Blackwell), PCIe 5.0 cards running at Gen4 |
| Cooler | Noctua NH-U14S TR4-SP3, single fan pushing air upward toward slots E–H |
| Case airflow | Top 2 × 140mm exhaust (FAN1), rear 120mm exhaust (FAN3), CPU fan on FAN2 |
| Storage | Samsung NVMe boot; ZFS pools "buffer" and "trunk" (18TB HDD, sdd) |
| BMC | ASPEED AST2500; web UI, KVM, fan control, sensors, event log |
| Software | Ubuntu, Docker, vLLM, rasdaemon, Prometheus + Loki + Grafana via Alloy |

**Slot map.** Slots A1–D1 sit below the socket, E1–H1 above it. The EDAC channel numbers do not follow slot letters in order:

| Slot | EDAC channel | How we know |
| --- | --- | --- |
| A1 | ch0 | BMC event log `ErrorA1` alongside ch0 errors |
| B1 | ch1 | BMC event log `ErrorB1` alongside ch1 errors |
| C1 | ch3 | BMC event log `ErrorC1` alongside ch3 errors |
| D1 | ch2 | Only channel missing while D1 was empty |
| E1 | ch6 | Only top-bank channel populated in one layout |
| F1–H1 | ch4, ch5, ch7 | Not individually confirmed |

**DIMM serials** (all Micron unless noted): 00345D45, 00325248, 00345D41, 00345D3B, 00345D3D, 00325251. The removed stick was Samsung M393AAK40B42-CAE, serial 0035555E.

## Timeline

Each test removed one suspect; the pattern only became clear once known-good parts errored in the same place. Newest first, times Pacific.

| When | Change or test | Result |
| --- | --- | --- |
| Oct 8, evening | 2+ hours of agentic load at 2933 | 0 errors over 9+ hours uptime; tok/s unchanged |
| Oct 8, \~10:30 | Memory clock 1600 → 1467MHz (DDR4-3200 → 2933) | First clean boot, load and inference |
| Oct 8, morning | Ran at 3200 after torqued reseat | \~200–250 CE/hour under load, spread over ch0, ch2, ch5, ch6 |
| Oct 8, \~01:00 | Ordered new 7663 (Anand, $1,750, 30-day refund) | Arrives Oct 14–16 |
| Oct 7, \~23:00 | Retightened frame screws fully, 1 → 2 → 3 | Boot fixed; errors down \~10–15× but not gone |
| Oct 7, 22:30 | CPU reseat with screws stopped at first resistance | Stuck at POST code 3D (memory/CPU init) |
| Oct 7, 21:20 | Pulled CPU; cleaned film off a band of pads | Pads intact; film removed with IPA |
| Oct 7, 13:00 | Clean top-bank sticks moved to slots A–D, 00345D45 removed | A1 errored again with known-good 00325248 → slot side, not DIMMs |
| Oct 7, morning | 17-hour run, all errors on A1 (00345D45) | \~13,000 CEs in scrubber-paced bursts; looked like a bad stick |
| Oct 6, 18:00 | Removed Samsung 0035555E | Its \~1 CE/second stream stopped |
| Oct 6, 16:00 | Matched serials to slots with dmidecode | Found the one Samsung among Microns |
| Oct 5, 21:00 | First DIMM swap: B1 stick → D1 | Errors stayed with slot B, not the stick |
| Oct 5, 18:00 | Top exhaust fans and BMC fans to 100% | E–H fell from 90–98°C to 47–53°C; errors continued |
| Oct 4, 22:08 | First MCE/EDAC burst in the kernel log | \~1 CE/second on mc0 csrow1 channel1 |

## Root cause analysis

**The most likely cause is the used CPU's memory controller lacking margin to drive 8-rank 3DS RDIMMs at 3200, made worse by under-torqued socket contact.** The new 7663 will confirm it: clean at 3200 on the new chip, and errors returning with the old one, would close the case.

| Suspect | Verdict | Evidence |
| --- | --- | --- |
| Heat | Real problem, not the error source | E–H reached 98°C but logged zero errors; all errors were on A–D at 50–67°C |
| Samsung 0035555E | Faulty, removed | \~1 CE/second in whichever slot it sat; also a different model from the other six |
| Micron 00345D45 | Cleared | Its 13,000-error run was slot A's fault; a known-good stick errored the same way in A1 |
| Other Micron DIMMs | Cleared | Each ran clean in the top bank, then errored in A or B |
| Socket contact | Contributing | Proper frame torque cut the error rate \~10–15×; residue film on a band of pads cleaned off |
| CPU memory controller | Prime suspect | Errors followed the A/B side across sticks, spread to other channels, and stopped at 2933 |
| Board | Unlikely, not ruled out | New board; only a CPU swap separates CPU from board traces |
| Memory voltage | Cleared | VDDQ 1.21/1.23V and VPP 2.56/2.58V on both banks, all in spec |

&#91;embedded content: memory signal path · 4 suspects and their verdicts\]

Every read crosses all four stages; only the CPU-side stages stayed suspect once known-good sticks errored in slots A and B.

Three data patterns pointed away from the DIMMs:

- **Varied ECC syndromes** (`aad2`, `8e6f`, `81ff`, `8348`…) mean many different DRAM chips and bits were hit. One failing chip on a stick would repeat the same few.
- **Climbing addresses within a burst**, about one per second, showed the patrol scrubber was the reader, not the workload. That is why bursts came every 1.5–2.5 hours regardless of load.
- **The same rank failing on two neighbouring channels at nearly equal rates** is a shared-path signature, not two independent bad sticks.

## Key concepts

**ECC, CE and UE.** ECC memory stores check bits with every word. A corrected error (CE) was fixed on the fly; an uncorrectable error (UE) was detected but not fixable, and in kernel memory it panics the machine. CEs do not wear hardware out, but a rising CE rate is the warning before a UE.

**MCE vs EDAC.** The CPU reports hardware faults through Machine Check Architecture (MCA) banks; the kernel prints them as `[Hardware Error]` lines. EDAC (`amd64_edac`) maps each one to a memory controller, rank (csrow) and channel, and keeps per-boot counters. rasdaemon stores the events in SQLite across reboots.

**Ranks and 3DS.** A rank is a set of DRAM chips the controller addresses together. These 128GB sticks are 8-rank 3DS (stacked dies), the heaviest electrical load a DDR4 channel carries. That is why they push a weak controller past its margin first.

**Patrol scrubber.** The memory controller reads all RAM in the background and corrects bad bits before two can pile up in one word. Errors flagged `Scrub` were found this way, which explains the regular bursts unrelated to workload.

**ECC syndrome.** Each CE records which bits were wrong. Many different syndromes on one channel point to the signal path (controller, socket, traces); a few repeating ones point to one bad DRAM chip.

**Milan I/O die.** Every EPYC 7003 chip has the same central I/O die holding all eight memory controllers. Core count and model do not change memory reliability; the individual chip's history does.

**DDR speed labels.** The BIOS shows the real clock; DDR transfers twice per clock. 1467MHz = DDR4-2933, 1600MHz = DDR4-3200. Server parts run only at standard steps (2666, 2933, 3200), so there is no 2996. Anything above 1600 is an overclock.

**Memory training.** At boot the BIOS tunes timing and voltage for every channel. After CPU or DIMM changes it retrains from scratch, which with 768GB of 3DS memory takes minutes.

**SP3 socket and force frame.** 4,094 spring pins press against the CPU pads. The frame's Torx screws must reach full torque (about 1.6 N·m, tightened fully in order 1 → 2 → 3 as printed on the socket). Stopping at first resistance leaves pins under-loaded: hangs at POST code 3D, or marginal channels.

**PSB vendor lock.** AMD Platform Secure Boot can fuse a CPU to Dell, HPE or Lenovo boards the first time it boots there. A never-installed chip cannot be locked; used pulls often are.

**BMC.** A separate ARM computer on the board, powered from standby. It runs whether the host is off, in BIOS or in Linux, and stores fan settings, sensors and the System Event Log (SEL) in its own flash.

## Tools and commands

The live `watch` pane (DIMM temperatures plus per-channel CE counts) and the BMC event log did most of the work.

**Memory errors**

```bash
sudo ras-mc-ctl --error-count          # CE/UE per rank and channel
sudo ras-mc-ctl --layout               # which channels and ranks hold memory
journalctl -k -b | grep -i -E 'edac|hardware error'
sudo sqlite3 /var/lib/rasdaemon/ras-mc_event.db \
  "select label, count(*), count(distinct address) from mc_event group by label;"
sudo sqlite3 /var/lib/rasdaemon/ras-mc_event.db \
  "select timestamp, address from mc_event where label='mc#0csrow#0channel#0' order by id desc limit 40;"
```

**Live monitoring pane**

```bash
sudo watch -n5 'ipmitool sdr type temperature | grep DDR4; ras-mc-ctl --error-count | awk "\$2>0 || NR==1"'
```

**Slots and DIMMs**

```bash
sudo dmidecode -t memory | grep -E 'Bank Locator|Serial Number|Part Number|Rank|Configured Memory Speed'
sudo ipmitool sel elist | grep -i -E 'ecc|memory' | tail   # BMC log names the slot (ErrorA1)
sudo ipmitool sel elist > ~/sel-backup-$(date +%F).txt && sudo ipmitool sel clear
```

**Sensors and fans**

```bash
sudo ipmitool sdr type temperature     # per-DIMM temps (TEMP_CPU1_DDR4A…H)
sudo ipmitool sdr type fan
sensors                                # Tctl / Tccd, NVMe, NIC
```

**Other tools that helped**

| Tool | Used for |
| --- | --- |
| BMC web UI | Fan modes and duty (Settings → FAN Settings), sensors, event log, remote KVM |
| BIOS Dr. Debug code | POST code 3D located the boot hang in memory/CPU init |
| BIOS AMD CBS → DRAM Timing | Overclock: Enabled, Memory Clock Speed 1467MHz |
| atop | Pressure stall (PSI), per-disk busy and `avio`; showed sdd bottlenecking model loads |
| htop, nvtop | Per-core load, the single-threaded vLLM EngineCore, GPU use and power |
| Grafana (Prometheus, Loki, Alloy) | CE rate over time; revealed the burst cadence and the improvement |
| `cpupower frequency-set -u` | Planned test of how much CPU clock speed matters to tok/s |

## Lessons learned

1. **Change one variable at a time, and record serial → slot every time.** The one shuffle without notes cost a test cycle.
2. **A part that fails in two places is the part; a place that fails with two parts is the place.** Moving known-good sticks into the suspect slot was the decisive test.
3. **Correlation in time is not cause.** The overheating was real and dangerous, but the hot DIMMs never logged an error.
4. **Read the pattern, not just the count.** Burst cadence, climbing addresses, varied syndromes and per-rank spread said more than the totals.
5. **Torque matters.** "Snug" on an SP3 frame is wrong. Use a torque driver or the orange AMD tool and tighten each screw fully in printed order.
6. **Never use cotton swabs on CPU pads or sockets.** They shed fibres. Use lint-free swabs or wipes with 99% IPA and let it dry fully.
7. **Warm the paste and twist the cooler off; never pry.** Clean and repaste every time the cooler comes off, covering the whole SP3 lid.
8. **Fan curves should follow the hottest part, not just the CPU.** The CPU read 60–70°C while DIMMs above it cooked.
9. **memtest86+ passing does not clear ECC hardware.** Single-bit errors are corrected before memtest sees them.
10. **Used server CPUs carry history you cannot see.** Buy new or from a seller with a real refund window, and stress-test inside that window.
11. **Don't mix DIMM models on one CPU.** The manual says so, and the odd stick out was faulty too.
12. **Downclocking memory is a legitimate fix.** 2933 cost no measurable inference speed here, because the GPUs, not memory bandwidth, set tok/s.
13. **Observability paid for itself.** Without the CE-rate graph, the bursts and the reseat's partial win would have been invisible. Some panels lied, though ("Boot time 57 years", "Since last CE"); trust raw EDAC counters over derived panels.

## Open items

The one with a deadline: **test the new 7663 before Anand's 30-day refund window closes**, even if it then goes on the shelf. A spare that turns out dead after the window is a $1,750 loss.

**Hardware**

- [ ] On arrival (Oct 14–16), photograph the new CPU's label, serial and pads before installing; keep all packaging
- [ ] Install it at 3200 with full frame torque and fresh paste; run 24–48 hours of load at zero CEs
- [ ] Optional proof: put the old CPU back for a day and confirm the errors return
- [ ] Return the Samsung 0035555E and ask for the matching Micron 144ASQ16G72PSZ-3G2E3
- [ ] Check the board's Newegg return deadline in case the new CPU does not fix it
- [ ] Check for a ROMED8-2T BIOS update and ASRock's memory QVL for the 128GB Microns
- [ ] Plan the final population: 8 matching sticks, or a manual-listed layout (the current 6-slot layout is not in ASRock's table)
- [ ] Print a PETG or ASA bracket for a fan blowing along slots E–H; improve clearance above the case

**Monitoring**

- [ ] Alerts on any CE increase and on UE > 0
- [ ] Fix "Boot time" (57 years), "Since last CE", GPU Memory Used units and the flat Network panel
- [ ] Scope CE panels to this boot using EDAC counters; rasdaemon timestamps are wrong (it logged today's errors as 2026-07-28)
- [ ] Stop rsyslog from duplicating kernel lines into Loki; drop or sample MCE/rasdaemon lines in Alloy
- [ ] Watch the falling Disk Free (/) trend; set Docker log rotation, Loki and Prometheus retention
- [ ] Raise journald `RateLimitBurst` so kernel MCE lines are not dropped
- [ ] Look into the tailscaled `magicsock` errors flooding the log
- [ ] Turn on NTP in the BMC and back up and clear the SEL now and then

