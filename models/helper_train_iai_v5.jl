# Optimal classification trees (Interpretable AI) for the master v5 models, called from v5_tree_models.ipynb.
#
# IAI is preloaded in the IAI system image: do NOT add `using IAI`. Run with the IAI channel:
#   julia +1.11.6/IAI/3.2.2 helper_train_iai_v5.jl <root> [max_depth=5] [minbucket=20]
#
# <root> holds one sub-folder per job (a CV fold or a final fit). Each job folder has
#   train.csv           feature columns, the 0/1 target `y` (1 = natural forest) and a sample weight `w`;
#   score_<name>.csv    rows to score (same feature columns; any other column is ignored).
# For every depth 1..max_depth the job fits one tree on train.csv and writes
#   p_<name>.csv        P(y = 1) for each score file, one column per depth (`depth_1` ...);
#   tree_depth_<d>_nodes.csv and importance_depth_<d>.csv (one row per node / feature), for plotting.
# Depth is NOT chosen here: the notebook picks it on the QC out-of-fold AUC, like the other models.
# For each fit, IAI tunes the complexity penalty `cp` on an internal split of that job's training rows.

using CSV, DataFrames

root      = ARGS[1]
max_depth = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 5
minbucket = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 20

function tree_nodes(lnr)
    rows = map(1:IAI.get_num_nodes(lnr)) do t
        leaf = IAI.is_leaf(lnr, t)
        (node = t, depth = IAI.get_depth(lnr, t), is_leaf = leaf,
         feature   = leaf ? "" : string(IAI.get_split_feature(lnr, t)),
         threshold = leaf ? NaN : IAI.get_split_threshold(lnr, t),
         lower     = leaf ? 0 : IAI.get_lower_child(lnr, t),
         upper     = leaf ? 0 : IAI.get_upper_child(lnr, t),
         n_train   = IAI.get_num_samples(lnr, t),
         p1        = get(IAI.get_classification_proba(lnr, t, check_leaf=false), 1, 0.0))
    end
    DataFrame(rows)
end

for job in sort(filter(d -> isdir(joinpath(root, d)), readdir(root)))
    dir   = joinpath(root, job)
    train = CSV.read(joinpath(dir, "train.csv"), DataFrame)
    cols  = setdiff(names(train), ["y", "w"])
    X, y, w = train[:, cols], train.y, Float64.(train.w)
    scores = Dict(replace(f, r"^score_|\.csv$" => "") => CSV.read(joinpath(dir, f), DataFrame)[:, cols]
                  for f in readdir(dir) if startswith(f, "score_"))
    out = Dict(k => DataFrame() for k in keys(scores))
    for depth in 1:max_depth
        t = @elapsed begin
            grid = IAI.GridSearch(IAI.OptimalTreeClassifier(random_seed=1, minbucket=minbucket, criterion=:gini),
                                  max_depth=depth)
            IAI.fit!(grid, X, y, sample_weight=w, validation_criterion=:auc)
            lnr = IAI.get_learner(grid)
            for (k, d) in scores
                out[k][!, "depth_$depth"] = IAI.predict_proba(lnr, d)[!, Symbol(1)]
            end
        end
        CSV.write(joinpath(dir, "tree_depth_$(depth)_nodes.csv"), tree_nodes(lnr))
        CSV.write(joinpath(dir, "importance_depth_$(depth).csv"), IAI.variable_importance(lnr))
        println("$job depth $depth: $(IAI.get_num_nodes(lnr)) nodes, $(round(t, digits=1)) s")
        flush(stdout)
    end
    for (k, d) in out
        CSV.write(joinpath(dir, "p_$k.csv"), d)
    end
end
