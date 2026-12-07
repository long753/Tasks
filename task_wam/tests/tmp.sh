uv run --locked --extra sim scripts/eval.py \
  --checkpoint outputs/train_goal_s20000_b4/last.pt \
  --suite libero_spatial --task-id 1 --episodes 5 \
  --video-dir outputs/train_goal_s20000_b4/eval_smoke

uv run --locked --extra sim scripts/eval.py \
  --checkpoint outputs/train_long_s20000_b4/last.pt \
  --suite libero_spatial --task-id 1 --episodes 5 \
  --video-dir outputs/train_long_s20000_b4/eval_smoke

uv run --locked --extra sim scripts/eval.py \
  --checkpoint outputs/train_object_s20000_b4/last.pt \
  --suite libero_spatial --task-id 1 --episodes 5 \
  --video-dir outputs/train_object_s20000_b4/eval_smoke

uv run --locked --extra sim scripts/eval.py \
  --checkpoint outputs/train_spatial_s20000_b4/last.pt \
  --suite libero_spatial --task-id 1 --episodes 5 \
  --video-dir outputs/train_spatial_s20000_b4/eval_smoke