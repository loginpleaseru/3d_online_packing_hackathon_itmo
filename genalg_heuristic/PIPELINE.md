# GENPACK Pipeline Specification

GENPACK is a KPI-guided, multi-objective 3D bin packing optimizer. It combines a constructive heuristic (MaxRects3D) with a Genetic Algorithm (GA) to achieve dense, stable, and multi-constrained cargo placement.

---

## 1. Input Validation & Feasibility
Before packing begins, the system validates every item against the container dimensions:
- **Feasibility Check:** Verifies if an item can fit within the (Width, Height, Depth) of the bin in *at least one* of its `allowed_rotations`.
- **Filtering:** Items that are fundamentally too large are skipped with a warning to prevent the GA from wasting cycles on impossible placements.

## 2. Phase 1: Constructive Heuristic (3D MaxRects)
The initial placement is generated using an enhanced **3D MaxRects** algorithm.

- **Free Space Management:** The bin is represented as a list of "Maximal Empty Cuboids" (Free Boxes). When an item is placed, it intersects with existing free boxes, which are then split into up to 6 new axial sub-boxes.
- **Support-Aware Placement:** Items are only placed if they meet the `min_support_threshold` (e.g., 50% of their base must rest on other boxes or the floor). This ensures structural integrity from the start.
- **Best-Fit Selection:** Items are placed in the free box that minimizes wasted volume and penalizes misalignment with container walls.

## 3. Phase 2: Optimization (Sliding Window GA)
The GA refines the results of Phase 1 by re-optimizing the most challenging items.

### 🧬 Genetic Operators (Deep Dive)
- **Encoding:** Uses a **Layer-Shelf structure**. Each chromosome is a sequence of layers, and each layer contains a set of items arranged in 2D shelves.
- **Selection (Aggressive Tournament):** Uses an **Adaptive Tournament Selection**. In early generations, the tournament size is small (10% of pop) to maintain diversity. Towards the end, it increases to 40% to aggressively converge on the best solution.
- **Crossover (Layer-Wise):** A one-point crossover that swaps whole layers between parents. This preserves "good sub-assemblies" (clusters of boxes that fit well together) while testing them in different vertical contexts.
- **Mutation (KPI-Informed):**
  - **Rotation Mutation:** Randomly flips an item's orientation based on its `allowed_rotations`.
  - **Structural Swap:** If the Center of Gravity (CoG) is poor, it reverses layer orders.
  - **Sliding Window Rollback:** By rolling back the last 10-20 items from Phase 1, the GA can re-arrange the most fragmented part of the bin.

## 4. Phase 3: Post-Processing & Validation
Final adjustments are made to ensure the pallet is ready for transport.

### 🛡️ Why Validation Still Checks (The "Rug Pull" and "Merge Logic")
Even with support-aware placement, items can fail the final validation for several reasons:

1. **System Logic Bugs (e.g. Duplication):** In complex pipelines like GENPACK, items are often "rolled back" and "re-optimized." If the merging logic is incorrect (e.g., adding an original item *and* its optimized version), the validator acts as a final fail-safe to sweep away duplicates.
2. **The "Rug Pull" Effect (Compactor):** The compactor shifts items towards the origin. If Item A rests on Item B, and B is shifted 25mm to the left, Item A's support area might suddenly drop below the 50% threshold. 
3. **Floating Point Precision:** Computers use finite precision (IEEE 754). While we use epsilons ($10^{-9}$), cumulative micro-movements during compaction can occasionally result in an "on-the-line" overlap that the strict validator rejects.
4. **Heuristic Space Splitting:** Large-scale MaxRects logic creates "free boxes." If a free box is incorrectly calculated to be slightly larger than actual empty space, an overlap is born.

**Validator Guarantees:** 
- **Bounds:** Guaranteed safe (Compactor never moves an item outside bin limits).
- **Overlaps:** Zero tolerance. If any two boxes intersect by more than $10^{-7}$mm, the offending box is removed.
- **Support:** Guaranteed stable. Items failing the final threshold are removed from the pallet.

---

## 5. Case Study: Analyzing Pipeline Logs
When you see logs like `Validator removed 15 items: overlaps=15`, it usually indicates a **Topological Integration Error**:
- **Phase 1:** Placed 29 items.
- **GA Re-optimization:** 15 items were rolled back.
- **Merge Error:** If the system adds the 15 re-optimized items *without* removing the 15 original placements, the validator will see 15 pairs of overlapping "ghost" boxes and remove them.
- **Defense:** GENPACK is designed with "Defense in Depth." Even if the GA or Heuristic makes a mistake, the final product is always guaranteed to be physically valid.

## 6. Optimization Strategy: Volume vs. Weight
A common question is: *"Why are my bins half-empty, and why is the GA not adding more items?"*

In logistic packing, there are two hard limits: **Volume** and **Weight**.
1. **Weight Bottleneck:** If your bin has `max_weight: 200kg`, and Phase 1 (MaxRects) packs 4 items of 50kg each, the bin is **100% full** legally. Even if there is 90% empty space, no more items can be added.
2. **Sequential Greed:** Phase 1 is a greedy heuristic. It takes the "best" volume fits it can find until the weight limit is hit. 
3. **The Role of GA (`ga_window_size`):**
   - If `ga_window_size: 0`, the GA is **additive-only**. It can only add more items to what MaxRects already placed. If MaxRects hit 200kg, the GA can do nothing.
   - If `ga_window_size: 20`, the GA **rolls back** the last 20 greedy placements. It then optimizes that entire pool together. This allows the GA to replace a "heavy and bulky" item with "many light" items that better utilize the volume.

**Recommendation:** For weight-sensitive loads, always set `ga_window_size` to at least 15-20. This gives the Genetic Algorithm the freedom to "re-decide" the greedy choices made in Phase 1.

---

## 7. Multi-Bin Execution
For large order sets, the pipeline runs in a loop:
1. Open a new bin.
2. Run Phase 1 + 2 + 3.
3. Remove packed items from the global pool.
4. Repeat if new items were packed. If a bin is opened but 0 items fit (due to constraints), the process terminates to avoid empty containers.

## 6. Visualization
- **Individual Bins:** Generates interactive Plotly HTML files and static PNGs showing 3D wireframes and color-coded items.
- **Side-by-Side (SBS):** Renders all pallets in a single 3D scene with horizontal offsets. This allows users to rotate and inspect the entire multi-pallet solution collectively.
