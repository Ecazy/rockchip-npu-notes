# M2-OBS-RESOURCE-ISOLATION — Core-local 资源观测审查

日期：2026-11-28。只读；无设备调用、无新地址/权限修改。

## 0. 结论

Core-local 资源候选存在，但当前不能作为物理 Core 执行证明。

- internal_addr[local_core_id]、allocation core、Tensor.PlanCoreId 是 runtime/planning 资源；
- 旧记录中的 internal0=0x000c6000、internal1=0x400c8000 只是低 32 位/runtime 填充值；
- 没有完整地址、地址域转换、物理归属或跨核访问权限证据；
- 不能因为 internal address 不同就认定不同物理 Core 执行。

## 1. 已确认的资源路径

- E43 command 从 exec_params+0x04 读 local_core_id，按 8 字节步长选择 exec_params+0x10 的 internal_addr。
- C-141/C-142 的旧记录显示 task0 internal0 low32=0x000c6000、task1 internal1 low32=0x400c8000；但只有低 32 位，且是 runtime 填充。
- C-160/C-158 的 allocation core/Tensor.PlanCoreId 是 FBS 静态字段；C-158 Header npu=2 不适用于 mask0x2 单核。
- B1/B2 同逻辑 core0 的成功不产生跨物理 core 资源证据。

## 2. 不能升级的原因

1. runtime 分配的地址不是物理地址。
2. low32 相等/不同不能推出完整地址或同一/不同物理资源。
3. host rknn3_tensor_mem 的 virt_addr/phys_addr/offset/buffer_id/core_id/priv_data 实际值未归档；C-186 已指出 Stage2 地址证据缺失。
4. 没有已验证的从 Task A 写、Task B 读的共享 core-local buffer（B2 BLOCKED）。
5. 没有安全的跨核资源读权限/地址域实验；修改未知地址/权限被禁止。

## 3. 可复用与不可复用

可复用：

- internal_addr/local_core_id 的 command 字节/读取路径；
- 已归档的 low32 观测与地址域分析；
- C-174 单 Core command 审计。

不可复用：

- 把 internal_addr low32 当物理地址；
- 把 allocation core/Tensor.PlanCoreId 当物理执行；
- 恢复旧 R3/R4/r6/r6b/r7 marker/资源 carrier；
- 用 B2 producer-consumer 路径（BLOCKED）。

## 4. 结论

Core-local 资源观测目前只能提供 PARTIAL/UNKNOWN 拓扑或地址线索，不能独立区分物理 Core0/Core1 执行。没有可冻结的物理资源观测实验。
