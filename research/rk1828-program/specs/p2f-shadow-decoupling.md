<!-- claims-header -->
# P2-F：NBUF 验证 shadow 解耦与隔离证据设计（纯离线）

> 本文件是 P2-F 的离线设计记录，不修改 P2-D-R3 镜像/程序，不修改固件、默认提交路径、地址掩码或 Gate 条件，不包含实机运行。P2-D-R3 继续作为离线收口版本保留；NBUF 实机访问与 RoPE 实机计算仍未验证。

## 1. 问题与约束

P2-D-R3 的 N1/N2/N3 验证程序把同一个参数 `a4` 同时用作：

- NBUF 目标偏移 `X`（`GUARD_BYTES <= X <= 0x47F00 - size`）；
- DRAM 哨兵 shadow 地址 `X`（程序在恢复 LSU DRAM path2 后读取 `[X, X+size)` 检查 `SHADOW_SENTINEL`）。

这使 R3 的原始判据具有“同偏移隔离”含义：如果地址扩展路径失效而回退到普通 DRAM 访问，访问 NBUF 偏移 `X` 会落到 DRAM 局部地址 `X`，从而污染/读取哨兵并被发现。

实机 RAW DRAM 分配器返回的堆局部地址约 `0x80000+`（例如 Gate 4A 的 `x_local=0x80100`），高于 NBUF 可用窗口上限 `0x47F00`。因此：

- 不能在不访问未分配低地址 DRAM 的前提下，把 DRAM shadow 分配到 `X <= 0x47F00`；
- P2-E 主机入口已对 N1/N2/N3 fail-closed（`SHADOW_OFFSET_EXCEEDS_NBUF_WINDOW`），未提交任务；
- 任何解耦方案必须保留证据语义，不能把独立地址 shadow 的通过结果追认为同偏移隔离证明。

## 2. 两种 shadow 的检查能力差异

| 检查能力 | 同偏移 shadow（R3：NBUF offset = DRAM shadow = X） | 独立地址 shadow（P2-F 候选：NBUF offset = X，DRAM shadow = Y） |
|---|---|---|
| 检测显式 shadow 区域是否被污染（数据/端口隔离） | 支持 | 支持 |
| 检测地址扩展失效后误访问 DRAM 同偏移 X（地址别名退化） | 支持：回退访问会命中同一 DRAM X 哨兵 | **不支持**：Y 不变不能证明未访问 DRAM X |
| 适配当前 RAW 高地址堆、无需访问未分配低地址 DRAM | 不支持（需 X <= 0x47F00） | 支持（Y 可为高地址已分配缓冲区） |
| 是否允许继续使用原 N1/N2/N3 验收结论 | 是（保持原 R3 证据） | **否**：必须作为独立变体并标记别名隔离未证明 |

结论：独立 shadow `Y != X` 只能证明“NBUF 操作没有破坏分配给它的 DRAM shadow `Y`、观测到的数据流正确”，不能证明“计算引擎没有在地址扩展失效时误访问 DRAM `X`”。即使 `Y` 字节完全不变，DRAM `X`（未分配或属于其它用途）仍可能被误访问。

## 3. 保留 R3 原始镜像与验收标准

1. `results/2026-12-17-p2d-r3-nbuf-validation/` 的 N0/N1/N2/N3 镜像、反汇编、审计与 manifest 哈希全部保持原样，不重新解释。
2. 原 N1/N2/N3 验收标准保持：原有同偏移 shadow 隔离判据不被删除或降低；原 R3 离线通过结论只在其原证据边界内有效。
3. 若未来实现解耦变体，必须使用独立协议/变体 ID（例如 `N1-D`/`N2-D`/`N3-D` 或 `protocol_revision=P2-F`）与独立归档，并在 metadata/诊断/验收结果中显式携带：
   - `shadow_mode = "independent_dram"`；
   - `same_offset_alias_isolation = "unverified"`（不可写成 pass）；
   - `data_path_isolation = "checked_against_allocated_shadow_Y"`；
   - `hardware_verified = false`（离线阶段）；N3 继续保持 `provisional_assumed`。
4. 验收器必须拒绝将 `N1-D/N2-D/N3-D` 的通过结果当作原 N1/N2/N3 或 Gate 4B/4C 的通过证据；原始 N1/N2/N3 若仍要求同偏移隔离，则其验收标准不变、继续等待能提供该证据的方案。

## 4. 最小参数解耦设计（仅设计，不在本轮实现）

- 保留 R3 的 64 B arg block 基础字段：`magic/case/result/offset/size/src/dst/seed/poll_limit/guard` 语义不变。
- 新增独立字段（候选：复用 R3 未读取的 `+0x28` 作为 `shadow_addr`，`+0x2c` 保留/为 0；因为 R3 程序不读取 `+0x28/+0x2c`，R3 镜像无需改动，但新变体必须使用新协议/变体标识以便验收器区分）。
- 新变体程序需分别校验：
  - `test_offset` 只参与 NBUF 偏移/guard/保留区/溢出边界检查；
  - `shadow_addr` 必须是主机分配的 DRAM 缓冲区地址，4 字节对齐，在 DRAM 本地窗口内，且与 image/arg/result/src/dst 六范围（shadow 使用 `[shadow_addr, shadow_addr+size)`）两两不重叠；
  - 程序不得把 `test_offset` 当作 DRAM 指针读取/写入；影子检查只访问 `shadow_addr`；
  - 诊断/元数据显式记录 `shadow_addr` 与 `same_offset_alias_isolation="unverified"`，不得写入 `CLNP` 之外的通过伪装（诊断最终是否升级 version 或增加 flag 位需实现前固定，但必须机器可读）。
- 主机入口（P2-E 后续扩展）应：
  - 对独立 shadow 变体分配高地址 DRAM shadow `Y`，按完整 `expected_*` 绑定；
  - 在结果中保留 `shadow_mode`、`same_offset_alias_isolation=unverified` 与 `hardware_verified=false`；
  - 不把 `Y` 未变写成“未发生 DRAM X 别名访问”的证据。

## 5. 不访问未分配低地址 DRAM 的独立别名判据研究

| 候选判据 | 可行性/结论 |
|---|---|
| 继续把 DRAM shadow 放在低地址 `X <= 0x47F00` | 需要 RAW/firmware 分配器支持低地址保留区或安全证明该区不归固件/堆使用；当前无此接口/证明，禁止访问未分配低地址 DRAM。 |
| 把 NBUF offset 提高到已分配高地址 `X` 使同偏移 | NBUF 可用窗口固定 `<0x48000`，高堆起点约 `0x80000`，字段语义也不允许；不可行。 |
| 用 host eDMA 直接读写未分配 DRAM `X` 作为哨兵 | 绕过资源归属、可能触发总线错误/破坏固件内存；禁止，不作为判据。 |
| 依靠硬件 fault/错误事件/NoC 探针观察是否访问 `X` | 当前没有已证明的非破坏性 fault 语义；Gate 4C 暂停且 NoC 探针不能证明 DRAM 别名；只能标记 unverified。 |
| 在已知分配的 DRAM 区域中配置地址选择器指向低地址别名 | 改变的是选择器/目标域配置，无法证明“NBUF path3 失效时默认回退到 DRAM local X”这一具体退化；不能替代同偏移判据。 |
| 差分运行 path3 NBUF 与 path2 DRAM `Y`、比较结果 | 可验证数据搬运和显式 DRAM 路径正常，但无法观测未分配的 `X`；不构成别名隔离证明。 |
| 由原厂/受控固件提供低地址可分配区间或 MMIO fault 记录 | 未来可能方向，但需要修改固件/分配策略、独立安全论证与用户批准；本轮不实施。 |

结论：在当前软硬件约束下，**没有已验证的、不访问未分配低地址 DRAM 的独立判据能够区分“地址扩展失效后误访问 DRAM X”**。因此 P2-F 的设计结论是：

- 独立 shadow 变体可用于高堆实机的数据路径准备验证，但必须标记 `same_offset_alias_isolation=unverified`；
- 原 N1/N2/N3 的同偏移隔离验收标准保持不变，不能因解耦变体通过而降低或替代；
- 若未来要求完整地址别名证明，必须先由单独批准的工作提供安全低地址分配/可观测 fault 判据，或由验收方明确接受“仅验证数据路径、不声称别名隔离”的有限结论。

## 6. 设计完成时的状态（随后由 §7 更新）

- P2-D-R3 保持离线收口；P2-E 主机入口完成 R1 修正；P2-F 初始设计完成，随后按用户指示实现变体并执行实机数据路径验证，见 §7。
- 原始 R3 镜像/归档保持不变；原 N1/N2/N3 同偏移验收标准不降低。
- Gate 4A PASS、Gate 4B 原始失败记录、Gate 4C 暂缓状态不变。
- 设计证据条目见 `CLAIMS.md` C-1912。

## 7. 变体实现与首次实机数据路径结果（2026-12-17）

- 实现：`tools/rk1828_nbuf_validation_programs.py` 增加 `shadow_variant=True` 路径与 `generate_all_shadow_variants()`，生成 `N1-D`/`N2-D`/`N3-D`；arg `+0x28` 作为独立 `shadow_addr`，NBUF `test_offset` 仅用于 NBUF 偏移/边界；诊断 flags 增加 `FLAG_SHADOW_INDEPENDENT` 与 `FLAG_ALIAS_ISOLATION_UNVERIFIED`；metadata/manifest 显式 `shadow_mode=independent_dram`、`same_offset_alias_isolation=unverified`。原始 R3 生成结果 code/image SHA256 未变。
- 离线归档与测试：`results/2026-12-17-p2f-shadow-variants/`（N1-D/N2-D/N3-D 全部离线审计通过）；`tests/test_p2f_shadow_variant.py`、P2-E 主机入口支持 `N*-D` 并保留 unverified 边界；R3 evaluator 默认拒绝带变体 flags 的诊断，只有 `shadow_variant=True` 可接受。
- 实机执行（每项独立归档、独立运行、设备锁 + 前后健康 oracle `0x15ad8318e64ce586` 全部通过；使用 `tools/rk1828_nbuf_live_entry.py`，保持 HOLD 默认与资源生命周期）：
  - **N0**：`results/2026-12-17-p2e-live-N0/`，`seed=17677, size=128`，通过；source/readback checksum `604572364`，dst payload 精确匹配，task_state=completed、restore_performed=1、ack_performed=1，硬件数据路径 `hardware_verified=true`。之前两次 `N0` 尝试因测试模式包含 FP16 NaN halfword 导致 DPU copy 校验和不一致（失败归档保留在 `N0-attempt1/attempt2`）；主机入口已对工作于 DPU copy 的 live case 增加 `PATTERN_CONTAINS_FP16_NAN` 预检，选用 0 个 FP16 NaN 的模式后通过。
  - **N2-D**：`results/2026-12-17-p2e-live-N2-D/`，LSU path3 NBUF 写/读回、guard/shadow 检查通过，`test_offset=0x10000`、独立 DRAM shadow `0x88800` 保持不变；`same_offset_alias_isolation=unverified`，`hardware_verified=true`。
  - **N1-D**：`results/2026-12-17-p2e-live-N1-D/`，`WR_DPU` 写 NBUF 偏移 `0x10000`、恢复后 LSU path3 读回 checksum `604572364` 与源一致，guard/shadow 检查通过；`same_offset_alias_isolation=unverified`，`hardware_verified=true`。
  - **N3-D**：`results/2026-12-17-p2e-live-N3-D/`，`RD_DPU` 从 NBUF 偏移 `0x10000` 读入并写 DRAM dst，checksum `604572364` 匹配、guard/shadow 检查通过；`same_offset_alias_isolation=unverified`，`hardware_verified=true`；原始 N3 同偏移达标判据仍保持 `provisional_assumed`。
- 证据边界：以上四项是真实硬件上的数据路径结果，但 N1-D/N2-D/N3-D 的独立高地址 shadow 不能证明地址扩展失效时不会误访问 DRAM `test_offset` 同偏移；原 R3 N1/N2/N3 同偏移验收标准仍未被追认通过，N1-D/N2-D/N3-D 归档明确记录 `same_offset_alias_isolation=unverified`。
- **后续 RoPE 三层实机结果（C-1915，raw spec §3.14）**：在相同同域 105 KiB NBUF 布局上完成 copy35k（跨 bank 35 KiB + guards）、multiply（p_cos/p_sin max_abs `0.000760`/`0.000488`）与 full RoPE（output max_abs `0.0017113685607910156`，与 P2-C 离线参考一致），均保留 `same_offset_alias_isolation=unverified` 边界。
