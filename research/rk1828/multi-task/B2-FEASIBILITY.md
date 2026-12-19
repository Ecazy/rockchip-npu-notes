# B2-FEASIBILITY — RV32 supervisor 是否足以完成 producer-consumer 传递

日期：2026-11-28。范围：只读已有代码、已有实验资产和已确认接口；无设备调用、无新候选、无 Runtime 逆向。

## 0. 结论

Result C：两条路线都缺乏已确认的可行入口。暂停 M3 依赖分支。

- Supervisor 路线：RV32 能读自己 Task 的 exec_params.io_addr[]，能完成自己的计算/轮询/完成上报；但没有已确认的“启动第二个 Task / 等待第二个 Task”接口，也没有已确认的跨 Task 地址交接机制。
- FBS 绑定路线：B2 在 Task1 input tensor index == Task0 output tensor index 的候选上未通过依赖验收；没有 IO 槽读回，地址关系未确认。现有证据没有给出另一个已确认的绑定字段/语义。
- 因而当前不能从已有资产直接构造 B2-S，也不能围绕一个已确认的 FBS 绑定接口做最小 adapter。

保留 B1 PASS、B2 BLOCKED；不继续投入依赖分支设备实验。

## 1. 检查项一：中间 buffer

状态：PARTIAL。生产者能拿到自己的输出地址，跨 Task 保持/交接未确认。

已直接证明：

1. E43/C-160 的 RV32 程序从 exec_params + 0x90 读 io_addr1（rk1828_emit_minconv.py:404），并以它作为 Task0 输出基址；B2 Task0 实际输出 sha 8218edee…，对 Zfull_A max_abs_diff 0.0006680488586425781。
2. Task1 adapter RV32 从 exec_params + 0x88 读 io_addr0；Task1-only adapter 模型把 host 提供的 NCHW 16ch Zfull_A 前 8ch 读入并 pack 到 internal scratch，设备输出 sha e7b92f47…，与标准 Task1 baseline 逐位相同。
3. 因此：单个 Task 内部，RV32 能读取一个有效 input/output buffer 地址，并完成读写；host rknn3_mem_sync 提供的 buffer 对该 Task 可见。

未证明：

- 没有任何现有 command 把 Task0 的 io_addr1 保存到一个跨 Task 可读的位置；当前程序在 Task0 完成后不保留地址。
- 没有任何实验证明 Task1 在同一次运行中拿到 Task0 的输出地址。B2 output1 在 A/B 下逐位相同，但对零输入参考误差 0.004459938 超过 ref_max/256=0.000305761，不能认定零/stale 输入或具体地址绑定失败。
- 没有已确认的共享 low-window、mailbox、internal 或 command memory 位置可被两个 Task 同时访问。

设计上可能、但未验证：Task0 command 能把 a4=io_addr1 写入自身输出 buffer 或某个 internal/命令区；Task1 再从固定地址读。这需要先证明写入位置、Task1 的访问权限和 runtime 不会覆盖。

## 2. 检查项二：地址传递

状态：UNCONFIRMED。没有已确认的 RV32 或 FBS 地址传递接口。

已直接证明：

- 已确认各 Task 的 exec_params 静态布局；B2 两端 tensor index 同为 1，但没有本次运行的实际 IO 槽读回，不能确认两地址是否相同。
- NNRV/exec_params 的布局是已知的：exec_params 在 NNRV+0x60 / image_base+0x70；Task 命令区在模型 network buffer 内连续。所以理论上可以从 Task0 的 image base 计算出 Task1 的 exec_params 地址。

仅架构上可能、未验证：

- Supervisor 计算 Task1 exec_params 地址并写入 io_addr0。未证明 command/exec_params 内存可写、CPU 是否有权限、写入是否在 runtime 填槽前/后被覆盖。
- 用 FBS 的 connect/category-3 tensor/共享 internal 等其它字段建立绑定。B2 的 same tensor index 候选未通过依赖验收，失败机制未确定；现有代码/静态审计没有给出另一个已确认语义。
- 固件字符串/xref 中有 rknpu_tasks_submit、rknpu_tasks_wait、Updated NPU task input/output...（rk1828_task_path_static.py:89-103；R6 数据流文档），只证明 runtime 存在这些路径，不提供 RV32 可调用地址、ABI、权限或调用时序。

结论：不能把“已知布局”写成“已知可写/可控制”。

## 3. 检查项三：执行控制

状态：UNCONFIRMED。RV32 只能控制自己的 Task 完成，不能独立启动/等待第二个 Task。

已直接证明：

- 每段 Task RV32 自己轮询 CSR 0x7d0，写 mailbox +0x0c=0 / +0x10=0xCAFFE000，读 +0x1c，满足 bit0 后写 PC+0x60=1。
- Host 端 rknn3_run 是模型级调用；rknn3_model_test 只暴露 global completed。B1/B2 都显示：host/runtime 负责提交两个 Task，不是 RV32 程序调用第二次 Task。
- B2 的依赖 A/B 都返回 global completed，但 Task1 output 不变；global completed 不能作为 per-Task 依赖成功或失败信号。

未证明：

- 没有已确认的 RV32 可写 task-submit/trigger 寄存器或 callable entry。
- 没有已确认的共享 Task0 状态/完成寄存器，可供 supervisor 判断 Task0 COMPLETED 后再启动 Task1。
- 固件存在 rknpu_tasks_submit/wait 字符串/xref，但没有进入指令级 ABI/权限/可调用入口；不能把它当作已掌握接口。

## 4. 检查项四：数据可见性

状态：INTRA_TASK_CONFIRMED / CROSS_TASK_UNCONFIRMED。

已直接证明：

- Task1 adapter 用 lh/sh 写入 Task1 internal scratch（offset +0x9200，9216 B），紧随其后的 E43 conv body 能正确读取；Task1-only adapter 设备运行 PASS，输出与标准 Task1 baseline 逐位相同。这证明同一 Task 内 CPU store → conv read 的可见性，以及 scratch 不被 body 覆盖。
- Host rknn3_mem_sync 提供的 Zfull buffer 能被 adapter 正确读取。这证明 host/device 同步后的输入可见性。

未证明：

- 没有建立 producer→consumer 的共享 buffer，因此跨 Task cache/coherence 未测试。
- 没有任何 fence/cache-maintenance 需求或效果的实测数据；若未来建立共享 buffer，必须先证明 Task0 写后对 Task1 的可见性。
- B2 输出不能证明 Task1 读了零输入。地址绑定、顺序、可见性、覆盖等尚未区分，不能为某一原因排序。

## 5. 路线判定

### 结果 A：Supervisor 可行？

不成立（当前证据）。缺少：RV32 可调用的 Task1 启动/等待入口、Task0 完成状态读回、跨 Task 共享地址和可见性。架构上可以设想“从已知 command/exec_params 布局写地址 + 启动”，但没有任何一项已被现有代码或实机证据确认。

### 结果 B：FBS 有明确绑定接口？

未确认。B2 的同 tensor index 候选没有通过依赖验收，但没有实际地址读回，不能确定绑定是否成立。现有 FBS 解析/审计只给出静态字段和 connect 名称，没有已确认的 producer→consumer buffer 绑定语义；没有可据以冻结的新字段。

### 结果 C：两条路线都缺乏可行入口？

选定。暂停 M3 依赖分支，保留 B1 PASS / B2 BLOCKED；若继续，应转向 M2 的独立多 Core 控制入口，建立新证据路径，不恢复旧 marker carrier 或 Q1。

## 6. 具体缺口

1. 共享地址：Task0 输出 buffer 的完整 device 地址如何被 Task1 获得；当前只有 Task0 自己可见的 io_addr1。
2. 访问权限：RV32 是否能写 Task1 的 exec_params/command memory；写入是否被 runtime 覆盖。
3. 启动/等待：是否存在 RV32 可调用的 task submit/wait/status 入口；当前只有 host 模型级 run 和 global completed。
4. 跨 Task 可见性：共享 buffer 建立后是否需要 fence/cache 维护；当前只有 intra-Task scratch 证据。
5. FBS 绑定：除 same tensor index 外，是否有已文档化/实机验证的 producer→consumer 绑定字段；当前无。

## 7. 明确不主张

- 不主张 RV32 supervisor 在原则上不可能。
- 不主张 FBS 没有别的绑定字段。
- 不主张 per-Task 硬件 completion 存在或可读。
- 不主张 M3 完成，也不把本结论转成 M2 证据。
- 不进行新的设备调用、冻结候选、marker、profile_ops、Q1 或 Runtime 逆向。

## 8. 来源

- research/rk1828-program/results/2026-11-28-b1-scmtc/B1-RESULT.md、B1-MANIFEST.json
- research/rk1828/multi-task/B2-RESULT.md、B2-MANIFEST.json、B2-COMPARISONS.json、B2-STATE-TRANSITIONS.json、B2-DATAFLOW.json
- B2-ADAPTER-BUILD.json、Task1 adapter 设备运行记录
- rk1828_emit_minconv.py、rk1828_min_container.py
- rk1828_task_path_static.py、RUNTIME-DATAFLOW-R6.md、ADDRESS-BINDING-EXPLANATION.md
- 机器可读：B2-FEASIBILITY.json
