# Plan - clean r17 fixture (faithful: every include deliverable is cited and carries cases)

## 0. Scope decisions
| C1 | include -> R1, R2, R4 |
| C2 | include -> R3 |

## 1. R -> WP -> case ledger
| R | Requirement | WP | Primary files | Cases |
|---|---|---|---|---|
| R1 | D1: [For harness test only] Add a 3rd (host-RAM) tier: Tier::HostResident for KV prefix entries between Resident/Backed and OnDisk | WP1 | radix.rs | V01 |
| R2 | D2: Extend GDN state residency (gdn_slot_ids/gdn_disk_ids) into the host tier for the KV/GDN radix cache | WP2 | radix.rs | V02 |
| R3 | D3: per-pin memory-tier control: pin-mode selector so a caller pinning a cache entry chooses its tier | WP3 | radix.rs | V01 |
| R4 | D4: Enable the host tier only on discrete GPU; gate it off on integrated/UMA GPUs | WP4 | radix.rs | V01 |

## 2. Config matrix
| gdn | V01 |

## 3. Reference borrow
| F1 | adopt -> WP1 |
