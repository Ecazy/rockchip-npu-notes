# Layer 0 图后端：首批算子提供者

有效结论见 CLAIMS C-1748–C-1750。入口 `tools/rk1828_layer0_backend.py`。

## 输入与边界

编译入口只读取实际 ONNX 和 `specs/layer0-kernel-profiles.json`，不读取整层trace。
提供者的离线导入入口严格核验 C-1724 直接装载计划的完整 SHA256，只导出已识别内核；
完整profile再由规范JSON SHA256固定，配置字、端口或来源变化均拒绝。
导入旧算子配置不等于从图生成整层计划，也不等于独立生成全部硬件字段。

固定几何是 FP16 `[1,280,576]`、9/3头、头宽64、MLP1536，epsilon为FP32表示的1e-5。
标量、mask或旋转公式超出profile时拒绝，不使用旧配置悄悄近似。
权重通过图角色绑定至权重生成器的payload槽，偏移不包含512B文件头；任意新权重数值仍未准入。

## 提供者合同

| 提供者 | 图宏 | 提交数 | 数据端口 | 工作区 |
|---|---|---:|---|---:|
| rmsnorm | norm1、norm2 | 7 | input/output紧凑16列面板；weight连续FP16 gamma | 645120B |
| q_projection | q_projection | 1 | 280×576输入/输出；576×576打包权重 | 0 |
| k_projection | k_projection | 1 | 280×576输入、280×192输出；576×192打包权重 | 0 |
| v_projection | v_projection | 1 | 同K，绑定独立V权重角色 | 0 |
| o_residual | o_residual | 1 | 280×576输入/输出/残差；576×576打包权重 | 0 |

紧凑面板的FP16元素位置为 `((col//16)*280+row)*16+col%16`，不含280→288的token padding。
`weight-pack32x16` 使用 `rk1828_weight_pack.pack_matrix`；gamma不是矩阵打包。
RMSNorm工作区是保守的两个322560B源区域跨度，内部偏移0/640/322560；不声称最小容量或完整物理访问足迹。
两次RMSNorm规范化后的七步配置完全相同，只绑定不同数据、gamma和workspace位置。

每步完整物化登记kick使用的配置组，而非继承全层上一算子的配置；符号地址改为具大小/布局的端口加相对偏移。
隔离片段含提交前poll及末次完成poll，不含初始化、IO装载或完成上报，不能直接当完整容器执行。
端口起点256B保守对齐，禁止外部端口重叠和原地别名；不把256B称为芯片最小对齐。

## 分配与失败关闭

后端以图调度的闭区间生命周期为绑定张量和局部workspace做256B first-fit分配。
只有 `last_use < birth` 才可复用；同一宏的输入/输出/workspace不因端点相同重叠。
消费者可约束尚未绑定的PV输出为compact16，但其 `physical_producer_bound=false`，不是PV准入。

默认六宏模式仅6/16宏绑定；未启用扩展时十个仍缺：Rotary Q/K、GQA K/V、QK/scale/mask、Softmax、PV、gate+SiLU、up×gate、down+残差。
局部分配1290240B不包含未绑定内核的全部需求，`allocation_complete=false`，不是完整层arena或可直接上机的布局。
`hardware_ready=false`、`execution_plan=null`；`--require-complete`在输出文件写入前拒绝，无冻结整层回退。

```bash
.venv/bin/python tools/rk1828_layer0_backend.py \
  --onnx results/2026-12-01-official-layer/layer0.onnx \
  --profiles specs/layer0-kernel-profiles.json \
  --projection-order vkq --out /tmp/layer0-backend.json
```

## 设备证据

### Attention 三提供者：仅离线（C-1756–C-1759）

新增 `--score-profiles specs/layer0-attention-profiles.json`；必须把代码绑定与硬件准入分开。
12个固定原语覆盖原65–167共103次提交，展开QK（含K pad/pack）20步、目标模式Softmax72步、PV（含V pad）11步。
QK按图边绑定K与Q，PV按图边绑定P与V；物理score/P为query-major、key轴pad288、每头compact16。
逻辑 `[1,9,key280,query280]` 为1411200B，物理为1451520B，不能再拿逻辑字节数作分配大小；在CPU比较时转置mask并排除padding再评分数学张量。
workspace分别为K pad/pack663552B、Softmax标量/shift/exp2921472B和V pad331776B。
原masked大常数不能掩盖点积错误：未mask与masked区域必须分别计误差预算。

原八捕获变体已在PV第三头后poll202超预算（47.076ms）返回诊断，最终Y失败；已停止设备队列，context捕获未执行。
原严格数学Softmax门也失败，max_abs0.0120912284>0.00390625，不能改判。
从原exp描述符原字读取的FP32 bias0x466f127f和FP16 slope0x65c5定义：

`bits = uint16(clip(RNE(FP32(FP32(x)*1477 + 15300.6240234375)), 0, 65535))`

将bits重释为FP16是其近似exp，exp(0)=0.97119140625而非1。中断样本的725760物理指数半字全部匹配该公式，shift区也逐字匹配FP16减max。
新CPU参考是描述符目标模式，不是重新放宽旧数学门；其归一化与实测Pmax_abs0.00048828125仅作信息性证据。原完整层CPU严格档和冻结位模式不得改动。

启用全部三个库后13/16宏可绑定，`bound_prefix`可构造到norm2的175提交事件流，但没有新完整RV32设备产物验收。
`attention_numeric_contract`明确数学Softmax严格门为false、attention/PV设备准入incomplete；新局部reuse8315904B未上机，也不含三MLP宏的完整需求。
默认不启用该库时保持原六/十宏产物相同。完整计划仍null，三个MLP宏仍缺，不称13宏硬件通过。

具体下一候选在 `results/2026-12-11-pv-rematerialize/`，仅对九个PV计算完整物化active组，228个kick建模状态全等、自检通过，未执行设备。
新窗口须独立新谓词/driver、双锁和前后健康、先单调用；不能续跑已停止的旧捕获队列或用新参考改写旧失败。

### Rotary/GQA 扩展（C-1751–C-1754）

增加 `--attention-profiles specs/layer0-rotary-profiles.json` 启用四个提供者：Q/K Rotary各27/9提交，K/V GroupedKVRepeat各9提交。
仅三个单头原语模板（乘cos/sin、旋转矩阵乘加、头复制），导入时逐项核对24/12/18个原始提交均可规范化为这些模板；完整库固定SHA256。
Rotary按实际语义展开为cos产品、sin产品和`sin产品@R+cos产品`，单独绑定两表和R；工作区分别645120/215040B。
GQA源头为`query_head//3`，输入3头、输出9头。所有端口compact16，无280→288 padding；不承认一般外部别名。

扩展模式10/16宏绑定，`bound_prefix`仅发射遇到首个未绑定节点前的八宏/64提交，绝不跳过QK去发射后面的O和norm2。
隔离片段间只消费前一片段的终结poll位置、保留下一片段的提交前poll，合并后有64kick/65poll。
`--allocation-policy disjoint`使所有已约束张量/workspace不复用；默认`reuse`仍按闭区间first-fit。
扩展模式局部reuse分配1827840B、全约束对象disjoint分配5376000B均不是完整层arena。

`results/2026-12-11-rotary-prefix/`先资格化七个完整阶段数组，再隔离配置物化与地址变化，最后保持端口相同，仅按语义IR生成QKV/VKQ两种前缀。
实际上机只使用八宏的3763200B独立端口帧，**没有上机认证局部reuse分配**；原121提交尾部仍冻结。
每臂五类输入各两个冷上下文，完整层与阶段条件门通过，43调用/86健康全部正常且双锁覆盖。
末两幅整arena相同，后续臂2257920B精确参考覆盖；首读反例保留，未知区只稳定，不证明无写。

```bash
.venv/bin/python tools/rk1828_layer0_backend.py \
  --onnx results/2026-12-01-official-layer/layer0.onnx \
  --profiles specs/layer0-kernel-profiles.json \
  --attention-profiles specs/layer0-rotary-profiles.json \
  --projection-order vkq --allocation-policy disjoint --out /tmp/layer0-native-prefix.json
```

剩余QK/scale/mask、Softmax、PV、gate+SiLU、up×gate、down+残差共六宏未绑定；完整编译仍拒绝，无全层回退或新性能结论。

### 首批六宏的历史集成（C-1748–C-1750）

`results/2026-12-11-ir-backend/prepare.py`是独立测试适配器：在冻结整层载体中替换六个提供者，
保留旧数据端口、其它宏和三处捕获，不是完整图后端。先隔离扩容，再验证195个kick建模状态相同的配置物化，
最后仅把两次RMSNorm共用workspace从645632移到7257600。两候选各五类输入、每类两个冷上下文通过完整输出和阶段门。

本证据准入所测集成及这一次workspace布局，不准入任意局部分配、任意地址/别名、未绑定算子、物理cache根因或性能改进。
