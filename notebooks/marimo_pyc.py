import marimo

__generated_with = "0.25.2"
app = marimo.App()

with app.setup:
    # Initialization code that runs before all other cells
    from typing import Any

    import marimo as mo
    import pandas as pd
    import plotnine as p9
    import torch
    from torch import nn
    from torch_concepts import AnnotatedTensor, ConceptVariable, EmbeddingVariable
    from torch_concepts.annotations import Annotations
    from torch_concepts.distributions import Delta
    from torch_concepts.nn import (
        BayesianNetwork,
        DeterministicInference,
        LearnablePrior,
        LinearEmbeddingToConcept,
        ParametricCPD,
    )
    from tqdm import tqdm



@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Generate some random data with half decent generative mechanisms.
    """)
    return


@app.function
def generate_synthetic_data(num_samples=1000):
    torch.manual_seed(42)

    # 1. Raw historical features [batch_size, input_dim=10]
    # Encodes product category features, pricing, baseline foot-traffic, etc.
    X = torch.randn(num_samples, 10)

    # 2. Product Categories (0: Low-value/Lunchbox, 1: Home/Toaster, 2: High-value/TV, 3: Tech/Computer)
    category_logits = X[:, 3:7]  # Use a slice of features to determine category
    category_idx = torch.argmax(
        category_logits, dim=1, keepdim=True
    ).float()  # [0, 1, 2, 3]

    # 3. Concepts with realistic dynamics and non-linearities
    # Weather severity / favorability (affects foot-traffic or appliance utility)
    c_weather = torch.sigmoid(X[:, 0:1] + torch.randn(num_samples, 1) * 0.5)

    # Marketing spend (Logarithmic/Diminishing returns non-linearity)
    raw_marketing = torch.relu(X[:, 1:2] + torch.randn(num_samples, 1) * 0.4)
    c_marketing = 1.0 - torch.exp(
        -1.5 * raw_marketing
    )  # Diminishing returns curve

    # Supply chain health / stock availability index
    c_supply = torch.sigmoid(X[:, 2:3] + torch.randn(num_samples, 1) * 0.2)

    # Promotional week indicator (Bernoulli-like binary/continuous pulse, e.g., ~15% of weeks have active promos)
    c_promo = (
        torch.sigmoid(X[:, 7:8] + torch.randn(num_samples, 1)) > 0.65
    ).float()

    # Price point based on category (normalized): Lunchbox (low) -> Tech (high)
    base_price = 20.0 + (category_idx * 150.0) + torch.abs(X[:, 8:9] * 10.0)

    # Concepts tensor combination: [weather, marketing, supply, promo, price_index]
    concepts_true = torch.cat(
        [c_weather, c_marketing, c_supply, c_promo, base_price], dim=1
    )  # [batch_size, 5]

    # 4. Non-Linear Demand Target (Y) with Category Interactions
    # Base demand varies by product tier (Cheaper items sell in higher volumes, tech/TVs have lower base volume)
    base_demand = 150.0 - (category_idx * 30.0)

    # Non-linear price elasticity (Exponential decay: higher price drops demand non-linearly)
    price_effect = -0.015 * torch.pow(base_price, 1.1)

    # Interaction term: Marketing is vastly more effective during a promotional week (Synergy)
    promo_marketing_synergy = c_marketing * c_promo * 60.0

    # Supply chain bottleneck non-linearity (if supply drops below 0.4, demand drops precipitously)
    supply_penalty = torch.where(
        c_supply < 0.4, -40.0 * (0.4 - c_supply), torch.zeros_like(c_supply)
    )

    demand = (
        base_demand
        + (30.0 * c_weather)
        + (55.0 * c_marketing)
        + (80.0 * c_promo)
        + promo_marketing_synergy
        + (45.0 * c_supply)
        + supply_penalty
        + price_effect
    )

    # Add realistic multiplicative/additive noise and round to unit sales counts
    demand = torch.clamp(
        demand + torch.randn(num_samples, 1) * 8.0, min=0.0
    ).round()

    return X, torch.cat([concepts_true, demand], dim=1)


@app.cell
def _():
    X, all_targets = generate_synthetic_data(10_000)
    return X, all_targets


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Targets also include the concept values, as the translation between embeddings and concepts is also learned during the network training.

    So the all targets tensor includes `[c_weather, c_marketing, c_supply, c_promo, base_price, demand]`, where only the last variable is our ${y}$
    """)
    return


@app.cell
def _(all_targets):
    all_targets
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    We use a special annotations class to mark these variables as concept and supply information if these are binary, categorical or continuous concepts. Higher cardinality is only really necessary for categorical concepts.
    """)
    return


@app.cell
def _(all_targets):
    c = all_targets[:, :5]
    y = all_targets[:, -1:]

    c = AnnotatedTensor(
        c,
        Annotations(
            labels=["weather", "marketing", "supply", "promo", "base_price"],
            types=[
                "continuous",
                "continuous",
                "continuous",
                "binary",
                "continuous",
            ],
            cardinalities=[1, 1, 1, 1, 1],
        ),
    )

    y = AnnotatedTensor(
        y,
        Annotations(["demand"], types=["continuous"], cardinalities=[1]),
    )
    return c, y


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Create a train test split so we can get an impression of the model.
    """)
    return


@app.cell
def _(X, c, y):
    train_size = int(0.8 * len(y))

    x_train, x_test = X[:train_size], X[train_size:]
    c_train, c_test = c[:train_size], c[train_size:]
    y_train, y_test = y[:train_size], y[train_size:]
    return c_test, c_train, x_test, x_train, y_test, y_train


@app.cell
def _():
    embedding_dims_slider = mo.ui.slider(
        value=32,
        steps=[8, 16, 32, 64],
        label="Embedding Dimensions",
        show_value=True,
    )
    embedding_dims_slider
    return (embedding_dims_slider,)


@app.cell
def _(embedding_dims_slider):
    embedding_dims = int(embedding_dims_slider.value)
    return (embedding_dims,)


@app.cell
def _(embedding_dims):
    input_var = EmbeddingVariable("input", distribution=Delta, size=10)
    latent = EmbeddingVariable("latent", distribution=Delta, size=embedding_dims)
    concepts = ConceptVariable(
        "concepts",
        members=["weather", "marketing", "supply", "promo", "base_price"],
        distribution=Delta,
    )
    demand = ConceptVariable("demand", distribution=Delta)
    return concepts, demand, input_var, latent


@app.cell
def _(embedding_dims):
    n_concepts = 5

    encoder = nn.Sequential(
        nn.Linear(10, embedding_dims),
        nn.GELU(),
        nn.Linear(embedding_dims, embedding_dims * 2),
        nn.GELU(),
        nn.Linear(embedding_dims * 2, embedding_dims),
        nn.GELU(),
    )

    concept_encoder = LinearEmbeddingToConcept(
        in_embeddings=embedding_dims, out_concepts=n_concepts
    )
    return concept_encoder, encoder, n_concepts


@app.cell
def _(
    concept_encoder,
    concepts,
    demand,
    embedding_dims,
    encoder,
    input_var,
    latent,
    n_concepts,
):
    class PositiveTaskPredictor(nn.Module):
        """Custom predictor that keeps the outcome positive, e.g., to model sales data"""

        def __init__(self, in_concepts, out_concepts, hidden_size):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(in_concepts, hidden_size),
                nn.GELU(),
                nn.Linear(hidden_size, hidden_size),
                nn.GELU(),
                nn.Linear(hidden_size, out_concepts),
                nn.Softplus(),
            )

        def forward(self, x):
            return self.net(x)


    task_predictor = PositiveTaskPredictor(
        in_concepts=n_concepts, out_concepts=1, hidden_size=embedding_dims
    )

    model = BayesianNetwork(
        variables=[input_var, latent, concepts, demand],
        factors=[
            ParametricCPD(
                input_var, parents=[], parametrization=LearnablePrior(10)
            ),
            ParametricCPD(latent, parents=[input_var], parametrization=encoder),
            ParametricCPD(
                concepts, parents=[latent], parametrization=concept_encoder
            ),
            ParametricCPD(
                variable=demand,
                parents=[concepts],
                parametrization={"value": task_predictor},
            ),
        ],
    )

    engine = DeterministicInference(model)
    return engine, model


@app.cell
def _(c_test, c_train, x_test, x_train):
    class Normalize:
        """Simple normalization class to normalize the input and concept data"""
        def __init__(self) -> None:
            self._is_fit = False

        def fit(self, tensor: torch.Tensor) -> None:

            if self._is_fit:
                raise ValueError("Was fit before")

            self.means = tensor.mean(axis=0)
            self.stds = tensor.std(axis=0)

            self._is_fit = True

        def transform(self, tensor: torch.Tensor) -> torch.Tensor:

            if not self._is_fit:
                raise ValueError("Must fit first befor transforming")

            return (tensor - self.means) / self.stds

        def fit_transform(self, tensor: torch.Tensor) -> torch.Tensor:
            self.fit(tensor)

            return self.transform(tensor)


    concept_normalize = Normalize()
    c_train_normalized = concept_normalize.fit_transform(c_train)
    c_test_normalized = concept_normalize.transform(c_test)

    input_normalize = Normalize()
    x_train_normalized = input_normalize.fit_transform(x_train)
    x_test_normalized = input_normalize.transform(x_test)
    return (
        c_test_normalized,
        c_train_normalized,
        x_test_normalized,
        x_train_normalized,
    )


@app.cell
def _(
    c_train_normalized,
    engine,
    model,
    n_concepts,
    x_train_normalized,
    y_train,
):
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    loss_fn = nn.MSELoss()


    def train(
        x_train: torch.Tensor,
        c_train: torch.Tensor,
        y_train: torch.Tensor,
        engine: DeterministicInference,
        loss_fn: Any,
        n_epochs: int = 5000,
    ) -> tuple[DeterministicInference, pd.DataFrame]:

        pbar = tqdm(range(n_epochs), desc="Starting")

        training_losses = []
        epochs = []

        for epoch in pbar:
            optimizer.zero_grad()
            out = engine.query(["concepts", "demand"], evidence={"input": x_train})

            out_values = out.params["value"]

            out_c: AnnotatedTensor = out_values[:, :n_concepts]
            out_t: AnnotatedTensor = out_values[:, -1:]

            concept_loss = loss_fn(out_c, c_train)
            task_loss = loss_fn(out_t, y_train)

            loss = concept_loss + 0.5 * task_loss
            loss.backward()

            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()

            training_losses.append(float(loss.detach().numpy()))
            epochs.append(int(epoch))

            if (epoch + 1) % 100 != 0:
                continue

            pbar.set_description(f"Loss: {loss.item():.3f} in epoch: {epoch + 1}")

        diagnostics_df = pd.DataFrame({"epoch": epochs, "loss": training_losses})

        return engine, diagnostics_df


    trained_engine, diagnostics_df = train(
        x_train=x_train_normalized,
        c_train=c_train_normalized,
        y_train=y_train,
        engine=engine,
        loss_fn=loss_fn,
        n_epochs=10_000,
    )
    return (diagnostics_df,)


@app.cell
def _(diagnostics_df):
    (
        p9.ggplot(diagnostics_df, p9.aes(x="epoch", y="loss"))
        + p9.geom_line()
        + p9.theme_minimal()
        + p9.scale_y_log10()
    )
    return


@app.cell
def _(c_test_normalized, engine, x_test_normalized, y_test):
    def task_rmse(out):
        return torch.sqrt(((out.params["value"] - y_test) ** 2).mean()).item()


    with torch.no_grad():
        no_knowledge = engine.query(
            ["demand"],
            evidence={
                "input": x_test_normalized,
                "concepts": c_test_normalized.tensor,
            },
        )


    mo.md(f"The model returns a RMSE of {task_rmse(no_knowledge):.2f}.")
    return


@app.cell
def _(c_test_normalized, engine, x_test_normalized, y_test):
    sample_idx = 5


    x_sample = x_test_normalized[sample_idx : sample_idx + 1]
    c_sample = c_test_normalized[sample_idx : sample_idx + 1]

    with torch.no_grad():
        demand_before_adjustment = engine.query(
            ["demand"],
            evidence={
                "input": x_sample,
                "concepts": c_sample.tensor,
            },
        )


    def data_table(
        target: float,
        prediction: float,
        weather: float,
        marketing: float,
        supply: float,
        promo: float,
        price: float,
    ):
        rows = [
            {
                "Target": target,
                "Prediction": round(prediction, 3),
                "Weather": round(weather, 3),
                "Marketing": round(marketing, 3),
                "Supply": round(supply, 3),
                "Promotion": round(promo, 3),
                "Price": round(price, 2),
            }
        ]
        return mo.ui.table(rows, selection=None)


    original_data_tbl = data_table(
                target=y_test[sample_idx : sample_idx + 1].item(),
                prediction=demand_before_adjustment.value.tensor.item(),
                weather=c_sample.tensor[:, 0].item(),
                marketing=c_sample.tensor[:, 1].item(),
                supply=c_sample.tensor[:, 2].item(),
                promo=c_sample.tensor[:, 3].item(),
                price=c_sample.tensor[:, 4].item(),
            )

    original_data = mo.vstack(
        [
            mo.md("The original data contained the following values:"),
            original_data_tbl, 
            mo.md(
                "With PyC we can simulate different 'what-if' scenarios, i.e., 'What if we put more budget into marketing?'."
            ),
        ]
    )

    original_data
    return data_table, original_data_tbl, sample_idx, x_sample


@app.cell
def _():
    from functools import partial

    partial_slider = partial(
        mo.ui.slider, start=-10, stop=10, step=0.1, value=0, show_value=True
    )


    simulation_sliders = mo.ui.array([
        partial_slider(label="Weather"),
        partial_slider(label="Marketing"),
        partial_slider(label="Supply"),
        partial_slider(label="Promotion"),
        mo.ui.slider(
            label="Price", start=0, stop=10, step=0.05, value=5, show_value=True
        )]
    )

    mo.vstack(simulation_sliders, justify="center", align="center")
    return (simulation_sliders,)


@app.cell
def _(
    data_table,
    engine,
    original_data_tbl,
    sample_idx,
    simulation_sliders,
    x_sample,
    y_test,
):
    c_sample_adjusted = dict(
        zip(
            ["weather", "marketing", "supply", "promo", "base_price"],
            [torch.tensor([[slider.value]]) for slider in simulation_sliders],
        )
    )

    c_sample_adjusted = {
        "input": x_sample,
    } | c_sample_adjusted


    with (
        torch.no_grad(),
    ):
        demand_after_adjustment = engine.query(
            ["demand"], evidence=c_sample_adjusted
        )

    mo.vstack(
        [
            "The original data contained the following values:",
            original_data_tbl,
            mo.md("We adjusted them for our simulation:"),
            data_table(
                target=y_test[sample_idx : sample_idx + 1].item(),
                prediction=demand_after_adjustment.value.tensor.item(),
                weather=c_sample_adjusted["weather"].item(),
                marketing=c_sample_adjusted["marketing"].item(),
                supply=c_sample_adjusted["supply"].item(),
                promo=c_sample_adjusted["promo"].item(),
                price=c_sample_adjusted["base_price"].item(),
            ),
            mo.md(
                "This gives us insights in how an input change adjusts the output of the network."
            ),
        ]
    )
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
