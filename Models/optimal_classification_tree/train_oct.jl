# Fit optimal classification trees (Interpretable AI) for the OCT notebooks.
#
# Run with the IAI Julia channel (IAI is preloaded in its system image, so there is no `using IAI`):
#   julia +1.11.6/IAI/3.2.2 train_oct.jl <root> [max_depth=5] [minbucket=20]
#
# <root> has one sub-folder per fit (a CV fold or a final fit). Each sub-folder holds
#   train.csv          the feature columns, the target `y` (1 = natural forest) and a sample weight `w`
#   score_<name>.csv   rows to score (same feature columns)
# For every depth 1..max_depth this script fits one tree on train.csv and writes
#   p_<name>.csv                P(forest) for each score file, one column per depth (depth_1, depth_2, ...)
#   tree_depth_<d>_nodes.csv    one row per node, used to draw the tree
#   tree_depth_<d>.json         the fitted tree (final fits only; load with IAI.read_json)
# The depth is chosen in the notebook. IAI tunes the complexity penalty inside each fit.

using DataFrames, DelimitedFiles

root      = ARGS[1]
max_depth = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 5
minbucket = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 20

function read_table(path)
    data, header = readdlm(path, ',', header=true)
    DataFrame(Float64.(data), vec(string.(header)))
end

function write_table(path, df)
    open(path, "w") do io
        println(io, join(names(df), ","))
        writedlm(io, Matrix(df), ',')
    end
end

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
    train = read_table(joinpath(dir, "train.csv"))
    cols  = setdiff(names(train), ["y", "w"])
    X, y, w = train[:, cols], Int.(train.y), train.w
    scores = Dict(replace(f, r"^score_|\.csv$" => "") => read_table(joinpath(dir, f))[:, cols]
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
        occursin("final", job) && IAI.write_json(joinpath(dir, "tree_depth_$(depth).json"), lnr)
        nodes = tree_nodes(lnr)
        open(joinpath(dir, "tree_depth_$(depth)_nodes.csv"), "w") do io
            println(io, join(names(nodes), ","))
            for r in eachrow(nodes)
                println(io, join([string(v) for v in r], ","))
            end
        end
        println("$job depth $depth: $(IAI.get_num_nodes(lnr)) nodes, $(round(t, digits=1)) s")
        flush(stdout)
    end
    for (k, d) in out
        write_table(joinpath(dir, "p_$k.csv"), d)
    end
end
