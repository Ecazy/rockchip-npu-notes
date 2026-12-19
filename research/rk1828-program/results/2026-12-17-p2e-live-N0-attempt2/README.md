<!-- claims-header -->

# P2-E Live Failure Record (`N0`)

- 第二次 N0 实机尝试（将主机缓冲对齐改为 256 B 后）：`seed=0x12345678,size=256` 仍含 FP16 NaN halfword，readback checksum 不一致；健康前后通过，资源 quarantined。随后改用不含 FP16 NaN 的 seed=17677,size=128 并通过，见 `../2026-12-17-p2e-live-N0/`。

## Original record fields

# P2-E Host Validation Entry (N0)

- `request_id`: `c2e85ca46680cf29fe4efd804253ee18`
- `ok`: `False`
- `validation_success`: `False`
- `engine_state_known`: `True`
- `may_reuse_resources`: `False`
- `resource_state`: `quarantined`
- `hardware_verified`: `False`
- `reason`: `NORMAL_CHECK_FAILED:failed normal checks: ['status_pass', 'exit_normal', 'stage_done', 'bounds_ok', 'readback_ok', 'readback_checksum', 'shadow_not_applicable', 'guard_not_applicable']; external_checks_failed:['dst_payload_expected']`

Authoritative claims ledger: [`CLAIMS.md`](../../CLAIMS.md).
Offline host-entry records do not establish NBUF hardware access.
