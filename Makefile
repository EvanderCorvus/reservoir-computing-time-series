# Edit config.json to tune. All knobs live there.

JULIA  ?= julia
PYTHON ?= python3
JL = $(JULIA) --project=.
CONFIG ?= config.json
N_ITER ?= 50

.PHONY: install train plot run toy lorenz tune clean help

help:
	@echo "make install   Install Julia deps"
	@echo "make toy       Generate toy sinusoid CSV"
	@echo "make lorenz    Generate Lorenz attractor CSV"
	@echo "make train     Train using $(CONFIG)"
	@echo "make plot      Plot the forecast using $(CONFIG)"
	@echo "make run       train + plot"
	@echo "make tune      Bayesian HPO over $(CONFIG) (N_ITER=$(N_ITER))"
	@echo "make clean     Remove generated forecast + plot"

install:
	$(JL) -e 'using Pkg; Pkg.instantiate()'

toy:
	$(PYTHON) scripts/gen_toy_data.py

lorenz:
	$(JL) scripts/gen_lorentz_data.jl

train:
	$(JL) -e 'using FinanceMarketsPredictor; train_and_evaluate("$(CONFIG)")'

plot:
	$(JL) -e 'include("src/plot_forecast.jl"); plot_forecast("$(CONFIG)")'

run:
	$(JL) src/main.jl

tune:
	$(JL) src/tune.jl $(CONFIG) $(N_ITER)

clean:
	@$(JL) -e 'using JSON; c=JSON.parsefile("$(CONFIG)"); rm(c["forecast_path"]; force=true); rm(c["plot_path"]; force=true); println("cleaned")'
