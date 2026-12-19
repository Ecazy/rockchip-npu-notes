<!-- claims-header -->

# P2-E Live Failure Record (`N0`)

- 第一次 N0 实机尝试：`seed=0x12345678,size=256`，测试模式含 FP16 NaN halfword，DPU Copy 后 source/readback checksum 不一致（status=data_mismatch）；健康前后通过，资源按策略 quarantined。保留失败归档。

## Original record fields

# P2-E Host Validation Entry (N0)

- `request_id`: `63e7919ef8a89263e78e5a1b1c54818f`
- `ok`: `False`
- `validation_success`: `False`
- `engine_state_known`: `True`
- `may_reuse_resources`: `False`
- `resource_state`: `quarantined`
- `hardware_verified`: `False`
- `reason`: `NORMAL_CHECK_FAILED:failed normal checks: ['status_pass', 'exit_normal', 'stage_done', 'bounds_ok', 'readback_ok', 'readback_checksum', 'shadow_not_applicable', 'guard_not_applicable']; external_checks_failed:['dst_payload_expected']`

Authoritative claims ledger: [`CLAIMS.md`](../../CLAIMS.md).
Offline host-entry records do not establish NBUF hardware access.
