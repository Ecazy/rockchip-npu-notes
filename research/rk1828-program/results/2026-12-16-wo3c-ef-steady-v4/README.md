<!-- claims-header -->
> 结论以 `research/rk1828-program/CLAIMS.md` 为准；本目录保留第四轮稳态回归尝试原始记录。

# 2026-12-16-wo3c-ef-steady-v4（第四轮稳态回归：Stage E1–E5 全部通过，捕获厂商代理异步收尾包时序）

- Stage E（`E1` 全部 5 个异构模型、`E2` 单核 `0x1/0x2/0x4/0x8` 与 2 核 `0x3/0x6/0xc` 及非法组合一致性、`E3` 全部 4 类有界异常恢复、`E4` 进程内 `1,000` 次 + 独立子进程 `100` 次连续运行与零残留审计、`E5` 互斥保护）全部一次通过。
- 进入 Stage F 交替测速时，`rknn3_vendor_bench` 进程退出后不足 `100 us` 即在同进程发起 `one_ours_trial()`，`_check_no_conflicting_active_channel()` 真实捕获到驻留 `rknn3_transfer_proxy`（`vid = 1`）仍在 `slot 0`（`+0x38 == 1`）异步转发前一次会话的 0 字节关闭帧并在未触卡前拒绝建连。
- 已在 `RkepTransport` 中对 `vid = 1` 槽位设置上限 `50 ms` 的异步尾包排空等待（超时仍拒绝），并在 Stage F 计时区间外加入对称的 `5 ms` 试次间隔，于 `2026-12-16-wo3c-ef-steady-v5` 完成全套回归。
