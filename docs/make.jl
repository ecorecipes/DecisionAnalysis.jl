using Documenter
using EcologicalInterfaces
using DecisionAnalysis

DocMeta.setdocmeta!(
    DecisionAnalysis, :DocTestSetup, :(using DecisionAnalysis);
    recursive = true
)

# Tutorials are rendered quarto vignettes copied into docs/src/tutorials by
# scripts/sync_vignettes.jl. The page list is built from the files on disk so
# it never has to be maintained by hand.
function tutorial_pages()
    dir = joinpath(@__DIR__, "src", "tutorials")
    isdir(dir) || return Pair{String, String}[]
    files = sort(filter(f -> endswith(f, ".md"), readdir(dir)))
    return map(files) do f
        title = f
        for line in eachline(joinpath(dir, f))
            m = match(r"^#\s+(.*)", line)
            if m !== nothing
                title = String(strip(m.captures[1]))
                break
            end
        end
        return title => "tutorials/" * f
    end
end

# The API reference is split over several pages: one page of every docstring was close
# to Documenter's size limit for a page of HTML.
reference = Any[
    "Certificates" => "certificates.md",
    "API Reference" => [
        "Beliefs, payoff tables and problems" => "api/problems.md",
        "Aggregators, regret and rules" => "api/rules.md",
        "Experiments and exact value of information" => "api/information.md",
        "Conception sets and dual analysis" => "api/conceptions.md",
        "Designs, waiting and sequential decisions" => "api/sequential.md",
        "Sample-based analysis" => "api/samples.md",
        "Model-based methods, study designs and estimation" => "api/methods.md",
        "Scenario designs" => "api/scenarios.md",
        "Risk attitude and multi-attribute utilities" => "api/utilities.md",
        "Linear programmes, reports, certificates and exceptions" => "api/programmes.md",
    ],
]
pages = Any["Home" => "index.md"]
tutorials = tutorial_pages()
# Case studies 22–35 replicate published analyses; 36–45 are illustrative applied examples.
# Separating replications from illustrative examples prevents readers from mistaking
# synthetic illustration numbers for published replications.
in_field(field) = page -> occursin(Regex("/\\d+_" * field * "_"), "/" * last(page))
is_illustrative_case = page -> begin
    m = match(r"/(\d+)_(ecology|epidemiology)_", "/" * last(page))
    m !== nothing && parse(Int, m.captures[1]) >= 36
end
ecology_all = filter(in_field("ecology"), tutorials)
epidemiology_all = filter(in_field("epidemiology"), tutorials)
tutorials = filter(p -> !(p in ecology_all) && !(p in epidemiology_all), tutorials)
ecology_rep = filter(!is_illustrative_case, ecology_all)
epidemiology_rep = filter(!is_illustrative_case, epidemiology_all)
ecology_ill = filter(is_illustrative_case, ecology_all)
epidemiology_ill = filter(is_illustrative_case, epidemiology_all)
isempty(tutorials) || push!(pages, "Tutorials" => tutorials)
case_studies = Any[]
isempty(ecology_rep) || push!(case_studies, "Ecology" => ecology_rep)
isempty(epidemiology_rep) || push!(case_studies, "Human epidemiology" => epidemiology_rep)
isempty(case_studies) || push!(pages, "Case studies (replications)" => case_studies)
applied_examples = Any[]
isempty(ecology_ill) || push!(applied_examples, "Ecology" => ecology_ill)
isempty(epidemiology_ill) || push!(applied_examples, "Human epidemiology" => epidemiology_ill)
isempty(applied_examples) || push!(pages, "Applied examples (illustrative)" => applied_examples)
# Certificates and the API reference come last: the manual leads with the tutorials
# and the case studies.
append!(pages, reference)

# Source links need a commit to point at. A checkout without commits (a fresh
# scaffold, a tarball) builds without them instead of failing.
has_commit = success(
    pipeline(
        `git -C $(@__DIR__) rev-parse HEAD`; stderr = devnull,
        stdout = devnull
    )
)
ei_dir = pkgdir(EcologicalInterfaces)
remote_kw = if has_commit
    ei_remotes = ei_dir === nothing ? Dict{String, Any}() :
        Dict{String, Any}(
            ei_dir => (
                Remotes.GitHub(
                    "ecorecipes",
                    "EcologicalInterfaces.jl"
                ),
                "main",
            )
        )
    (; repo = Remotes.GitHub("ecorecipes", "DecisionAnalysis.jl"), remotes = ei_remotes)
else
    (; remotes = nothing)
end

# Strict: no `warnonly`, so a docstring left out of the manual, a broken `@ref` or a
# failing doctest fails the build.
makedocs(;
    remote_kw...,
    modules = [DecisionAnalysis, EcologicalInterfaces],
    checkdocs_ignored_modules = [EcologicalInterfaces],
    sitename = "DecisionAnalysis.jl",
    authors = "Simon Frost",
    format = Documenter.HTML(;
        prettyurls = get(ENV, "CI", "false") == "true",
        canonical = "https://ecorecipes.github.io/DecisionAnalysis.jl",
        repolink = "https://github.com/ecorecipes/DecisionAnalysis.jl",
        edit_link = "main"
    ),
    pages = pages
)

"--no-deploy" in ARGS || deploydocs(;
    repo = "github.com/ecorecipes/DecisionAnalysis.jl.git",
    devbranch = "main"
)
