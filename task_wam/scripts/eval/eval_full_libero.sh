# Evlauate the Step 60000 checkpoint on the Libero suite
echo "Evaluating on Libero Spatial"
uv run --locked scripts/eval/eval.py \
  --checkpoint outputs/train_full_gated_s100k_b32/step_60000.pt \
  --suite libero_spatial --episodes 5 \
  --video-dir outputs/train_full_gated_s100k_b32/eval_step_60000/spatial

echo "Evaluating on Libero Object"
uv run --locked scripts/eval/eval.py \
  --checkpoint outputs/train_full_gated_s100k_b32/step_60000.pt \
  --suite libero_object --episodes 5 \
  --video-dir outputs/train_full_gated_s100k_b32/eval_step_60000/object

echo "Evaluating on Libero Goal"
uv run --locked scripts/eval/eval.py \
  --checkpoint outputs/train_full_gated_s100k_b32/step_60000.pt \
  --suite libero_goal --episodes 5 \
  --video-dir outputs/train_full_gated_s100k_b32/eval_step_60000/goal

echo "Evaluating on Libero Long"
uv run --locked scripts/eval/eval.py \
  --checkpoint outputs/train_full_gated_s100k_b32/step_60000.pt \
  --suite libero_10 --episodes 5 \
  --video-dir outputs/train_full_gated_s100k_b32/eval_step_60000/long


# Evlauate the Step 70000 checkpoint on the Libero suite
echo "Evaluating on Libero Spatial"
uv run --locked scripts/eval/eval.py \
  --checkpoint outputs/train_full_gated_s100k_b32/step_70000.pt \
  --suite libero_spatial --episodes 5 \
  --video-dir outputs/train_full_gated_s100k_b32/eval_step_70000/spatial

echo "Evaluating on Libero Object"
uv run --locked scripts/eval/eval.py \
  --checkpoint outputs/train_full_gated_s100k_b32/step_70000.pt \
  --suite libero_object --episodes 5 \
  --video-dir outputs/train_full_gated_s100k_b32/eval_step_70000/object

echo "Evaluating on Libero Goal"
uv run --locked scripts/eval/eval.py \
  --checkpoint outputs/train_full_gated_s100k_b32/step_70000.pt \
  --suite libero_goal --episodes 5 \
  --video-dir outputs/train_full_gated_s100k_b32/eval_step_70000/goal

echo "Evaluating on Libero Long"
uv run --locked scripts/eval/eval.py \
  --checkpoint outputs/train_full_gated_s100k_b32/step_70000.pt \
  --suite libero_10 --episodes 5 \
  --video-dir outputs/train_full_gated_s100k_b32/eval_step_70000/long


# Evlauate the Step 80000 checkpoint on the Libero suite
echo "Evaluating on Libero Spatial"
uv run --locked scripts/eval/eval.py \
  --checkpoint outputs/train_full_gated_s100k_b32/step_80000.pt \
  --suite libero_spatial --episodes 5 \
  --video-dir outputs/train_full_gated_s100k_b32/eval_step_80000/spatial

echo "Evaluating on Libero Object"
uv run --locked scripts/eval/eval.py \
  --checkpoint outputs/train_full_gated_s100k_b32/step_80000.pt \
  --suite libero_object --episodes 5 \
  --video-dir outputs/train_full_gated_s100k_b32/eval_step_80000/object

echo "Evaluating on Libero Goal"
uv run --locked scripts/eval/eval.py \
  --checkpoint outputs/train_full_gated_s100k_b32/step_80000.pt \
  --suite libero_goal --episodes 5 \
  --video-dir outputs/train_full_gated_s100k_b32/eval_step_80000/goal

echo "Evaluating on Libero Long"
uv run --locked scripts/eval/eval.py \
  --checkpoint outputs/train_full_gated_s100k_b32/step_80000.pt \
  --suite libero_10 --episodes 5 \
  --video-dir outputs/train_full_gated_s100k_b32/eval_step_80000/long


# Evlauate the Step 90000 checkpoint on the Libero suite
echo "Evaluating on Libero Spatial"
uv run --locked scripts/eval/eval.py \
  --checkpoint outputs/train_full_gated_s100k_b32/step_90000.pt \
  --suite libero_spatial --episodes 5 \
  --video-dir outputs/train_full_gated_s100k_b32/eval_step_90000/spatial

echo "Evaluating on Libero Object"
uv run --locked scripts/eval/eval.py \
  --checkpoint outputs/train_full_gated_s100k_b32/step_90000.pt \
  --suite libero_object --episodes 5 \
  --video-dir outputs/train_full_gated_s100k_b32/eval_step_90000/object

echo "Evaluating on Libero Goal"
uv run --locked scripts/eval/eval.py \
  --checkpoint outputs/train_full_gated_s100k_b32/step_90000.pt \
  --suite libero_goal --episodes 5 \
  --video-dir outputs/train_full_gated_s100k_b32/eval_step_90000/goal

echo "Evaluating on Libero Long"
uv run --locked scripts/eval/eval.py \
  --checkpoint outputs/train_full_gated_s100k_b32/step_90000.pt \
  --suite libero_10 --episodes 5 \
  --video-dir outputs/train_full_gated_s100k_b32/eval_step_90000/long