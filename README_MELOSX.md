# MeloSX — NCE + TPU Offload + 4GB/A12 Survival Edition

**MeloSX** 是基于官方 **MeloNX 2.7**（上游源自 Ryujinx / Ryubing）深度魔改的 iOS Nintendo Switch 模拟器分支，专为 **4GB 内存 / Apple A12–A14 设备** 以及 **Rootless 越狱 / TrollStore** 环境打造，并与原版 MeloNX 独立共存（独立应用名、Bundle ID 与 URL Scheme）。

---

## 核心架构升级

### 1. ARM64 NCE 原生指令执行引擎 (`Ryujinx.Cpu/Nce`)
- 针对 64 位 Switch ARM64 游戏直接采用 **1:1 宿主机虚拟地址映射 + 原地 AArch64 二进制补丁重写**（重写 `SVC`、`BRK`、`TPIDRRO_EL0`、`TPIDR_EL0`、`CNTFRQ_EL0`、`CNTPCT/CNTVCT_EL0`），绕过重型 JIT 翻译。
- 显著节省数百 MB 的 JIT 缓存内存，并大幅释放 Apple Silicon CPU 核心算力。
- 完整保留 Apple Darwin 保留寄存器 `X18` 与宿主机上下文；遇到 32 位游戏或地址窗口受限时自动无感回退至 `LightningJitEngine`。

### 2. 类 Google TPU GPU 卸载与确定性数据流模式 (`TPU Mode`)
在 NCE 大幅降低 CPU 负载、但移动端 GPU（如 A12 4 核 GPU）仍高度饱和的背景下，借鉴 **Google TPU 脉动阵列（Systolic Dataflow）+ 异构分流** 思想：
- **内部渲染降压**：提供 **Balanced (0.67×，削减 ~55% 片段着色负载)** 与 **Ultra (0.50×，削减 ~75% 片段着色负载)** 两档 TPU 模式。
- **0% GPU 缩放与锐化卸载 (`TpuUpscaleBridge.swift`)**：通过双缓冲 `.shared` 共享激活环，把帧超分（Lanczos-3）与 3×3 边缘锐化分片卸载到空闲的 NCE CPU NEON/AMX 核心（Apple `Accelerate vImage`，iOS 15+ / A12 全系可用），并可选 **MPS FP16 混合后端**。
- **纹理重压缩与内存池化**：强制启用 4× 压缩纹理转码（BCn → ETC2/ASTC），在 MoltenVK 层开启 `MTLHeap`、`CommandPooling`、`PreallocateDescriptors`、`PrefillMetalCommandBuffers` 与 `MTLFence` 确定性管线，并启用 `4 MiB` Vulkan 子分配池与多线程后台着色器编译。

### 3. 4GB / A12 极限防闪退与 RAM Donor 生存栈
- **弹性 RAM Donor (`MLXRamDonor` / `RamDonor.swift`)**：Donor 分配粒度从 `256 MiB` 精细化降至 `64 MiB`（支持最低 `16 MiB` 尾部回收），4GB 设备自动扩展至最多 8 个 Donor，并将最小有效捐赠门槛降至 `64 MiB`。
- **物理页主动归还 (`DonatedMemory` / `MemoryReclaim`)**：释放时调用 `MADV_FREE_REUSABLE` 立即降低 Jetsam `phys_footprint`，低内存模式回收粒度降至 `256 KiB`，并合并相邻空闲区间。
- **主动 Jetsam 预警与缓存收紧 (`HostMemoryBudget` / `GpuContext`)**：每 30 帧主动轮询 `os_proc_available_memory`，低内存设备收紧纹理/缓冲区缓存上限（`96–256 MiB` / `64–192 MiB`），危机压力下自动执行深度驱逐与限频非阻塞 GC，JIT 缓存上限同步降至 `192 MiB`。

### 4. 一键硬件预设与独立共存
- 独立 Bundle ID：`com.liao.MeloSX` 与 `com.liao.MeloSX.RamDonor`，独立 URL Scheme：`melosx://`、`melosxcode://`，可与官方 MeloNX 同时安装。
- 在 **设置 → Graphics**（全局及单游戏配置均支持）顶部提供：
  - **A12 / 4GB Survival**：一键开启 `NCE + TPU Ultra (0.50×) + CPU-AMX 0% GPU 缩放 + 低内存极限生存 + 掌机 720p 基准`。
  - **TPU Balanced**：一键开启 `NCE + TPU Balanced (0.67×) + 自动分流`。

---

## 安装指南

GitHub Actions 每次推送会自动构建并产出两个安装包（在仓库 **Actions → Build MeloSX iOS IPA & TrollStore TIPA → Artifacts** 中下载）：

1. **`MeloSX-TrollStore.tipa`（推荐：TrollStore / Rootless 越狱设备）**
   - 已预置并嵌入 DER 权限签名：`get-task-allow`、`dynamic-codesigning`、`increased-memory-limit`、`extended-virtual-addressing`、`increased-debugging-memory-limit`。
   - 直接通过 **TrollStore** 安装即可自带 JIT 与大内存权限。
2. **`MeloSX-unsigned.ipa`（常规自签 / SideStore / PlumeImpactor / LiveContainer）**
   - 使用 PlumeImpactor、SideStore 或付费开发者证书自签安装，配合 StikDebug 等工具启用 JIT。

> **合规声明**：本仓库不包含任何受版权保护的 Nintendo Switch 固件、密钥（`prod.keys`）或游戏镜像，请从您合法拥有的主机自行导出。

## 致谢与许可
- 上游项目：[MeloNX](https://starforgejo.dev/projects/MeloNX)（Stossy11 及贡献者）与 [Ryujinx / Ryubing](https://git.ryujinx.app/)。
- 本项目沿用 **GNU General Public License v3.0 ([LICENSE.txt](LICENSE.txt))** 开源许可。
