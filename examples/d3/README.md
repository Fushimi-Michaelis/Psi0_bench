# Ψ0 的 D3 微调与部署

D3 使用 Ψ0 的 Qwen3-VL 视觉语言骨干和六层 ActionTransformer。冻结骨干，微调动作头，使用原生 flow 目标和 10 个采样步。HUMANO 附录 C.2 描述了扩维规则：兼容张量直接加载，变化的轴复制重叠范围，新增行列保留新模型的初始化。HUMANO 的 Dex3 示例读取单路头部 RGB 和 46 维状态，输出 40×78。D3 读取头部、左腕、右腕 RGB 和 55 维实测状态，输出同一坐标布局的 40×55 绝对目标。训练使用 240×320 图像和原生颜色增强，部署只执行训练配置中的缩放和裁剪。[HUMANO 附录 C.2](https://arxiv.org/html/2611.41337v1#A3.SS2)

## 数据与权重

使用已按回合划分的 40 Hz LeRobot 数据。每行的 `observation.state` 是当前实测值，`action` 是该控制间隔结束时的目标。两列均为 55 个 float32，依次为世界系底盘 x、y、yaw，底座系左掌和右掌各 6 个 xyz 与旋转向量，左右手各 20 个关节角。图像列为 `observation.images.cam_head`、`observation.images.cam_left_wrist`、`observation.images.cam_right_wrist`。指令从该帧的 LeRobot 任务索引取得。窗口在同一 episode 内读取 0–39 的偏移，末尾按 LeRobot 的约定重复最后一帧。

使用上游发布的 Baseline VLM 目录 `psi0/pre.fast.1by1.2601091803.ckpt.ego200k.he30k` 和动作头目录 `psi0/postpre.1by1.pad36.2601131206.ckpt.he30k`。后者的状态和动作均为 36 维，学习到的时间位置表长度为 16；D3 同时迁移状态投影、动作输入输出投影和时间位置表。[官方权重目录](https://huggingface.co/USC-PSI-Lab/psi-model/tree/main/psi0)

## 原生训练入口

在安装了 Ψ0 训练依赖的仓库根目录运行，并按上游 `.env.sample` 设置工作区的 `.env`（含 `PSI_HOME`）。将 `DATA` 指向包含 `train/` 和 `held_out/` 两个 LeRobot 导出目录的绝对路径，`VLM` 和 `HEAD` 分别指向上述完整权重目录。统计脚本仅接收训练集；多个训练集可依次传入，并按相同顺序传给训练器。各列的 min/max 随训练配置保存在 `run_config.json`。按集群分配的卡数设置 `NPROC`。

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python examples/d3/compute_bounds.py "$DATA/train"
torchrun --standalone --nproc_per_node="${NPROC:-1}" scripts/train.py finetune_d3_psi0_config \
    --exp d3 --train.name finetune --train.output-dir "$OUT" \
    --data.root-dir "$DATA" --data.train-repo-ids train --data.val-repo-ids held_out \
    --model.model-name-or-path "$VLM" --model.pretrained-action-header-path "$HEAD"
```

部署时保留运行目录下的 `run_config.json` 和 `checkpoints/ckpt_<step>/model.safetensors`，将 benchmark 的 `D3_PSI0_CHECKPOINT` 指向所选 `ckpt_<step>` 目录。若训练和部署的文件布局不同，以 `D3_PSI0_VLM_ASSETS` 指向同版本的 Qwen 配置、分词器与图像处理器目录。
