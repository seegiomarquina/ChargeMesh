# ChargeMesh AI
### Intelligent EV Charging Networks, Autonomous Energy Management & Infrastructure Optimization

**Day 34 | Daily Data Science & DSA Challenge**

Deep Learning · Graph Neural Networks · Reinforcement Learning · Operations Research · Energy Intelligence

---

## Abstract

ChargeMesh AI is an advanced computational research framework designed to investigate electric vehicle charging infrastructure, spatiotemporal energy demand forecasting, intelligent resource allocation and autonomous battery energy management.

The framework integrates Graph Convolutional Networks (GCNs), Gated Recurrent Units (GRUs), reinforcement learning, mathematical optimization, statistical uncertainty estimation and graph-based algorithms into a unified energy intelligence architecture.

ChargeMesh AI extends conventional predictive analytics by exploring how forecasting models can inform resource distribution, infrastructure resilience, dynamic pricing, carbon-aware energy scheduling and adaptive battery control.

The project establishes a reproducible simulation environment for investigating next-generation EV charging networks and sustainable energy management strategies.

---

## 1. Problem Statement

The expansion of electric vehicle infrastructure introduces several interconnected challenges:

- Unpredictable charging demand across geographical regions.
- Charging station congestion and infrastructure overload.
- Limited electricity availability during peak demand.
- Inefficient distribution of energy resources.
- Increasing electricity expenditure and carbon emissions.
- Uncertainty in charging demand forecasts.
- Infrastructure vulnerability during charging station outages.
- Suboptimal battery charging and discharging decisions.

ChargeMesh AI investigates these challenges through predictive intelligence, constrained optimization and adaptive decision-making.

## 2. Research Objectives

- Develop a spatiotemporal graph neural network for EV charging demand forecasting.
- Evaluate the contribution of spatial network relationships through ablation experiments.
- Quantify predictive uncertainty using Monte Carlo dropout and conformal prediction.
- Optimize energy distribution under infrastructure and supply constraints.
- Investigate fairness-aware resource allocation.
- Simulate dynamic pricing and charging demand response.
- Optimize battery energy storage for cost and carbon objectives.
- Develop a reinforcement learning agent for adaptive battery dispatch.
- Evaluate network resilience under simulated infrastructure failures.
- Solve and verify a Hard-level algorithmic optimization problem.

## 3. System Architecture

```mermaid
flowchart TD
    A[Synthetic EV Charging Infrastructure] --> B[Spatiotemporal Data Engineering]
    B --> C[Weighted Charging Network]
    B --> D[Gradient Boosting Baseline]
    C --> E[Graph Convolutional GRU]
    E --> F[Charging Demand Forecasting]
    D --> F
    F --> G[Predictive Uncertainty]
    F --> H[Energy Allocation Engine]
    F --> I[Dynamic Pricing Intelligence]
    F --> J[Battery Storage Optimization]
    G --> K[Infrastructure Stress Testing]
    H --> L[Fairness-Aware Optimization]
    J --> M[Reinforcement Learning Agent]
    M --> N[Autonomous Energy Decisions]
    O[Bitmask Dynamic Programming] --> P[Infrastructure Connection Optimization]
    K --> Q[Research Intelligence]
    L --> Q
    N --> Q
    P --> Q
    I --> Q
    Q --> R[Scientific Reports and Visualizations]
```

## 4. Project Scale

| Research Component | Configured Scale |
|---|---:|
| Synthetic charging observations | 51,840 |
| EV charging stations | 24 |
| Simulation regions | 4 |
| Simulation duration | 90 days |
| Forecasting approaches | 4 |
| Historical lookback window | 12 hours |
| Monte Carlo dropout samples | 40 |
| Infrastructure stress configurations | 20 |
| Cost-carbon optimization configurations | 21 |
| Reinforcement learning episodes | 3,500 |
| RL environment interactions | 84,000 |
| Q-table parameters | 132,000 |
| Randomized grid stress scenarios | 100 |
| Battery control strategies | 4 |
| DSA deterministic tests | 6 |
| DSA randomized exhaustive tests | 150 |
| Optimization and physical constraint checks | 18 |
| Analytical visualizations | 33 |

## 5. Dataset and Infrastructure Simulation

ChargeMesh AI generates an integrated synthetic dataset representing 24 EV charging stations distributed across four simulated geographical regions:

- Mumbai
- Thane
- Navi Mumbai
- Pune

The infrastructure is represented through synthetic coordinates, weighted graph connections, charging capacities and station-specific demand characteristics.

### Dataset Features

| Category | Features |
|---|---|
| Temporal | Timestamp, hour, weekday, weekend patterns |
| Environmental | Temperature, renewable energy share |
| Infrastructure | Station capacity, charger count, charger power |
| Economic | Electricity tariff |
| Mobility | Traffic index, estimated vehicle arrival rate |
| Energy | Charging demand, infrastructure utilization |
| Geospatial | Synthetic station coordinates and network distances |

### Data Generation Methodology

The synthetic demand-generation process incorporates:

- Morning and evening charging peaks.
- Station-specific demand characteristics.
- Weekend consumption patterns.
- Temperature-dependent demand variation.
- Temporal demand persistence.
- Spatial interactions between neighbouring charging stations.
- Progressive charging demand growth.
- Stochastic demand fluctuations.

All datasets are generated programmatically using reproducible random seeds.

No external datasets, API credentials or confidential information are required.

## 6. Spatiotemporal Graph Neural Network

The primary forecasting architecture combines spatial graph convolution with temporal recurrent learning.

### Graph Construction

Charging stations are represented as graph nodes, while weighted edges represent simulated spatial relationships.

The network construction process includes:

- Distance-based nearest-neighbour connectivity.
- Exponential distance weighting.
- Minimum Spanning Tree augmentation.
- Self-loop integration.
- Symmetric adjacency normalization.

The normalized adjacency matrix is defined as:

$$
\hat{A} = D^{-1/2}(A+I)D^{-1/2}
$$

### Neural Architecture

| Layer | Function |
|---|---|
| Graph Convolution | Spatial feature aggregation |
| Local Feature Encoder | Station-specific feature representation |
| Residual Connection | Preservation of local information |
| Layer Normalization | Training stabilization |
| GRU | Temporal dependency modelling |
| Dropout | Regularization and uncertainty estimation |
| Fully Connected Layers | Charging demand regression |

### Training Configuration

- PyTorch-based custom neural architecture.
- AdamW optimizer.
- Smooth L1 loss.
- Adaptive learning-rate scheduling.
- Gradient clipping.
- Early stopping.
- Chronological training, validation and testing partitions.

The forecasting task uses historical observations to estimate charging demand one hour ahead.

## 7. Comparative Forecasting Framework

Four forecasting approaches are evaluated:

| Model | Purpose |
|---|---|
| Persistence Forecast | Naive temporal benchmark |
| Histogram Gradient Boosting | Traditional machine learning baseline |
| Local GRU | Temporal learning without graph aggregation |
| Graph Convolutional GRU | Joint spatial and temporal learning |

### Evaluation Metrics

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Coefficient of Determination (R²)
- Weighted Absolute Percentage Error (WAPE)

### Graph Ablation Study

The graph-enabled architecture is compared against a graph-free GRU model to investigate whether spatial information improves forecasting performance.

Graph-based performance improvements are measured empirically rather than assumed.

Numerical results are generated during execution and stored in the model comparison reports.

## 8. Predictive Uncertainty Intelligence

### Monte Carlo Dropout

The trained graph neural network performs 40 stochastic forward passes with dropout enabled.

The resulting prediction distribution is used to estimate:

- Mean predicted demand.
- Lower and upper uncertainty bounds.
- Empirical interval coverage.
- Network-level forecast variability.

### Conformal Prediction

Station-specific residual quantiles are calculated using validation-period observations to construct nominal 90% prediction intervals.

The framework evaluates:

- Station-level empirical coverage.
- Mean prediction interval width.
- Network-wide forecast reliability.

These intervals are experimental uncertainty estimates. Temporal dependence and validation-set reuse limit standard conformal coverage guarantees.

## 9. Charging Station Queueing Intelligence

ChargeMesh AI incorporates an M/M/c queueing approximation to investigate charging station congestion.

The analytical framework estimates:

- Vehicle arrival rates.
- Charging service rates.
- Queue utilization.
- Probability of waiting.
- Expected waiting time.
- Queue stability.

Queue utilization is defined as:

$$
\rho = \frac{\lambda}{c\mu}
$$

Where:

- λ represents the vehicle arrival rate.
- μ represents the service rate per charger.
- c represents the number of chargers.

Stations with utilization greater than or equal to one are classified as unstable under the assumed queueing model.

## 10. Energy Resource Optimization

### Priority-Weighted Energy Allocation

Linear programming is used to distribute limited energy resources across charging stations while respecting infrastructure capacity and available supply.

The objective is:

$$
\max \sum_{i=1}^{N} w_i x_i
$$

Subject to:

$$
\sum_{i=1}^{N}x_i \leq E
$$

$$
0 \leq x_i \leq \min(d_i,c_i)
$$

Where:

- x represents allocated energy.
- w represents station priority.
- d represents requested energy.
- c represents station capacity.
- E represents available network energy.

### Fairness-Aware Energy Distribution

A two-stage lexicographic optimization framework first maximizes minimum proportional demand coverage and subsequently maximizes priority-weighted utility.

Fairness is evaluated using Jain's fairness index:

$$
J(x)=\frac{(\sum_i x_i)^2}{N\sum_i x_i^2}
$$

The framework compares conventional priority allocation against max-min fairness allocation.

## 11. Dynamic Charging Pricing

ChargeMesh AI investigates utilization-dependent electricity pricing through a synthetic constant-elasticity demand response model.

The framework evaluates:

- Dynamic electricity prices.
- Price-adjusted charging demand.
- Infrastructure overload reduction.
- Simulated charging revenue.
- Capacity-constrained energy delivery.

Price elasticity is represented using:

$$
D_{new}=D_{base}\left(\frac{P_{new}}{P_{base}}\right)^{-\epsilon}
$$

The pricing module is a controlled simulation rather than a validated consumer behaviour model.

## 12. Battery Energy Storage Optimization

The battery optimization engine determines hourly charging, discharging and grid electricity purchasing decisions.

### Operational Constraints

- Battery storage capacity.
- Maximum charging and discharging power.
- Charging and discharging efficiency.
- Minimum state of charge.
- Energy conservation.
- Terminal state-of-charge requirements.

Battery energy evolution is represented as:

$$
SOC_{t+1}=SOC_t+\eta_c C_t-\frac{D_t}{\eta_d}
$$

The optimization framework evaluates electricity expenditure and battery throughput costs against a no-storage baseline.

## 13. Carbon Intelligence and Multi-Objective Optimization

ChargeMesh AI incorporates simulated hourly carbon intensity based on renewable and fossil energy contributions.

The multi-objective optimization engine investigates trade-offs between operating expenditure and estimated carbon emissions.

The normalized objective function is:

$$
\min\left(w\frac{C}{C_0}+(1-w)\frac{E}{E_0}\right)
$$

Where:

- C represents operating expenditure.
- E represents estimated carbon emissions.
- C₀ and E₀ represent baseline values.
- w represents the relative cost preference.

The framework evaluates 21 objective-weight configurations and identifies nondominated candidate solutions.

A balanced strategy is selected using equal normalized cost and carbon preferences.

## 14. Reinforcement Learning for Autonomous Battery Dispatch

The third development stage introduces a custom reinforcement learning environment for adaptive battery control.

### State Representation

The agent observes discretized representations of:

- Battery state of charge.
- Electricity price.
- Network charging demand.
- Carbon intensity.
- Hour of the day.

### Action Space

| Action | Battery Decision |
|---:|---|
| -1.0 | Full-power discharge |
| -0.5 | Partial discharge |
| 0.0 | Idle |
| +0.5 | Partial charging |
| +1.0 | Full-power charging |

### Learning Algorithm

The agent uses tabular Q-learning with epsilon-greedy exploration.

The Bellman update is:

$$
Q(s,a)\leftarrow Q(s,a)+\alpha[r+\gamma\max_{a'}Q(s',a')-Q(s,a)]
$$

### Reward Engineering

The reward function incorporates:

- Electricity expenditure.
- Estimated carbon emissions.
- Battery throughput costs.
- Improvement relative to a no-storage baseline.
- Terminal state-of-charge deviation.

### Training Configuration

| Parameter | Value |
|---|---:|
| Training episodes | 3,500 |
| Interactions per episode | 24 |
| Total environment interactions | 84,000 |
| Learning rate | 0.12 |
| Discount factor | 0.98 |
| Initial exploration rate | 1.00 |
| Minimum exploration rate | 0.05 |
| Q-table parameters | 132,000 |

Domain randomization introduces varying demand and electricity price conditions during training.

## 15. Autonomous Strategy Benchmarking

Four battery control strategies are evaluated over held-out simulated demand profiles.

| Strategy | Methodology |
|---|---|
| No Storage | Direct electricity purchasing |
| Rule-Based | Electricity price threshold decisions |
| Q-Learning | Learned adaptive battery policy |
| Offline Optimal LP | Perfect-information optimization benchmark |

The comparative evaluation measures:

- Total operating expenditure.
- Estimated carbon emissions.
- Combined cost-carbon objective.
- Peak grid electricity demand.
- Battery energy throughput.
- Terminal state-of-charge deviation.

The offline linear programming benchmark has access to future information and therefore represents a different information setting from adaptive control.

## 16. Infrastructure Resilience and Robustness

ChargeMesh AI investigates infrastructure vulnerability through three complementary experiments.

### Network Outage Simulation

Charging stations are progressively removed according to graph centrality rankings.

The framework evaluates remaining infrastructure capacity, network connectivity and distance-constrained demand redistribution.

### Infrastructure Stress Testing

Twenty demand and electricity supply configurations investigate energy availability under varying infrastructure pressures.

### Monte Carlo Grid Stress Simulation

One hundred randomized scenarios introduce variations in:

- Charging demand.
- Electricity prices.
- Carbon intensity.
- Hourly consumption patterns.

The resulting distributions are used to investigate the robustness of rule-based and reinforcement learning control strategies.

## 17. Data Structures and Algorithms Challenge

### LeetCode 1595 — Minimum Cost to Connect Two Groups of Points

**Difficulty:** Hard

**Algorithm:** Bitmask Dynamic Programming

**Concepts:** Memoization, Bipartite Graphs, Combinatorial Optimization, State Compression

**Problem Link:**  
https://leetcode.com/problems/minimum-cost-to-connect-two-groups-of-points/

### Problem Description

Given two groups of points and a connection cost matrix, determine the minimum total cost required to ensure that every point in both groups is connected to at least one point in the opposite group.

### Project Integration

The algorithm is applied to a simulated energy infrastructure planning problem involving:

- Eight energy substations.
- Six EV charging zones.
- Distance-dependent connection costs.
- Minimum-cost infrastructure connectivity.

The implementation reconstructs the selected connections and verifies their total cost.

### Dynamic Programming Approach

The state DP(i, mask) represents the minimum remaining connection cost, where i is the current point in the first group and mask represents the connected points in the second group.

The recurrence is:

$$
DP(i,mask)=\min_j[C_{ij}+DP(i+1,mask\lor 2^j)]
$$

After all points in the first group have been processed, any remaining unconnected points in the second group are connected using their minimum available connection costs.

### Python Implementation

```python
from functools import lru_cache


class Solution:

    def connectTwoGroups(self, cost):

        m = len(cost)
        n = len(cost[0])

        min_column_cost = [
            min(cost[i][j] for i in range(m))
            for j in range(n)
        ]

        @lru_cache(None)
        def dp(i, mask):

            if i == m:

                return sum(
                    min_column_cost[j]
                    for j in range(n)
                    if not (mask & (1 << j))
                )

            return min(
                cost[i][j] + dp(
                    i + 1,
                    mask | (1 << j)
                )
                for j in range(n)
            )

        return dp(0, 0)
```

### Complexity Analysis

| Complexity | Value |
|---|---|
| Time | O(M × N × 2ᴺ) |
| Space | O(M × 2ᴺ + N) |
| Optimization technique | Memoization |
| State representation | Bitmask |

### Example

```python
cost = [
    [15, 96],
    [36, 2]
]

print(Solution().connectTwoGroups(cost))
```

Expected output:

```text
17
```

### Algorithm Verification

The verification framework includes:

- Six deterministic test cases.
- 150 randomized exhaustive verification cases.
- Comparison against brute-force bipartite edge-cover enumeration.
- Optimal connection reconstruction.
- Six computational benchmark configurations.

This demonstrates the practical integration of advanced algorithmic problem-solving with abstract energy infrastructure optimization.

## 18. Visual Intelligence Studio

The project includes 33 analytical visualizations across three development stages.

### Core Network Intelligence

- Weighted EV charging network.
- Hourly charging demand profiles.
- Spatiotemporal demand heatmaps.
- Forecasting model comparison.
- Neural network training convergence.
- Predictive uncertainty visualization.
- Charging station congestion analysis.
- Energy allocation comparison.
- Battery storage scheduling.
- Network outage resilience.
- Optimal infrastructure connections.
- DSA computational benchmarking.
- Interactive 3D demand landscape.
- Executive intelligence dashboard.

### Advanced Energy Intelligence

- Conformal prediction intervals.
- Station-level forecast reliability.
- Dynamic pricing analysis.
- Fairness-aware energy distribution.
- Infrastructure stress matrix.
- Carbon emissions analysis.
- Cost-carbon Pareto frontier.
- Intelligent battery dispatch.
- Interactive charging network digital twin.
- Advanced research dashboard.

### Autonomous Grid Intelligence

- Reinforcement learning convergence.
- Energy control strategy comparison.
- Battery behaviour analysis.
- Grid stress distributions.
- Learned Q-learning policy heatmap.
- Animated EV charging network.
- Interactive 3D battery trajectory.
- Autonomous grid executive dashboard.

## 19. Research Validation and Reproducibility

The project incorporates multiple levels of computational verification.

| Validation Component | Methodology |
|---|---|
| Forecasting | Chronological held-out evaluation |
| Graph architecture | Graph-free ablation study |
| Uncertainty | Empirical interval coverage |
| Energy allocation | Supply, capacity and demand constraints |
| Battery optimization | Energy balance and storage constraints |
| Reinforcement learning | Held-out strategy evaluation |
| Robustness | Randomized stress simulation |
| DSA correctness | Deterministic and exhaustive randomized testing |
| Reproducibility | Fixed random seeds and generated reports |

All numerical performance results are produced during execution rather than predefined in the documentation.

## 20. Technology Stack

| Technology | Application |
|---|---|
| Python | Core development |
| PyTorch | Graph neural networks and recurrent learning |
| NumPy | Numerical computation and reinforcement learning |
| Pandas | Data processing and feature engineering |
| Scikit-learn | Machine learning baselines and evaluation |
| SciPy | Linear programming and mathematical optimization |
| NetworkX | Graph construction and network analytics |
| Matplotlib | Scientific visualization |
| Plotly | Interactive 3D visualizations |
| Pillow | Animated network visualization |
| Google Colab | Computational development environment |
| GitHub | Version control and research documentation |

## 21. Repository Structure



## 22. Installation and Execution

### Install Dependencies

```bash
pip install numpy pandas scipy scikit-learn torch networkx matplotlib plotly pillow
```

### Google Colab

1. Open a Google Colab notebook.
2. Select a GPU runtime for neural network training, if available.
3. Execute Part 1 — Core Charging Network Intelligence.
4. Execute Part 2 — Advanced Energy Decision Intelligence.
5. Execute Part 3 — Reinforcement Learning and Autonomous Grid Simulation.
6. Review generated research reports and visualizations.

All three stages should be executed sequentially within the same runtime.

The project supports CPU execution, although GPU acceleration is recommended for neural network training.

## 23. Potential Industrial Applications

The methodologies explored in ChargeMesh AI could contribute to future research in:

- Electric vehicle charging infrastructure.
- Smart grid energy management.
- Intelligent transportation systems.
- Renewable energy integration.
- Battery energy storage systems.
- Charging station capacity planning.
- Energy demand forecasting.
- Sustainable urban infrastructure.
- Electricity resource allocation.
- Carbon-aware energy management.
- Infrastructure resilience planning.
- Adaptive energy control systems.

Operational implementation would require verified infrastructure data, electrical engineering validation and appropriate safety and regulatory review.

## 24. Research Limitations

- All charging observations and infrastructure coordinates are synthetic.
- Forecasting performance reflects the simulated data-generation process.
- Queueing analysis relies on simplified arrival and service assumptions.
- Electricity tariffs and price elasticity parameters are illustrative.
- Carbon emission factors are not verified grid measurements.
- Energy allocation does not model detailed electrical power-flow constraints.
- Battery degradation is represented through a simplified throughput proxy.
- The reinforcement learning agent uses discretized states and actions.
- The offline optimization benchmark has perfect future information.
- The digital twin is a simplified computational representation rather than a live infrastructure replica.
- The framework has not been validated for real-world electrical grid control.

ChargeMesh AI is intended exclusively for educational and computational research purposes.

## 25. Future Research Directions

- Integration with verified EV charging station datasets.
- Graph Attention Networks for adaptive spatial relationships.
- Temporal Graph Transformers.
- Multi-agent reinforcement learning for distributed charging control.
- Model Predictive Control for real-time battery scheduling.
- Vehicle-to-Grid energy optimization.
- Electrical power-flow constrained resource allocation.
- Real-world electricity tariff integration.
- Federated learning across charging networks.
- Battery electrochemical degradation modelling.
- Distributionally robust energy optimization.
- Live infrastructure digital twin development.

## 26. Key Technical Contributions

ChargeMesh AI demonstrates the integration of multiple computational disciplines within a single research framework:

- Custom spatiotemporal graph neural network development.
- Comparative machine learning evaluation.
- Graph architecture ablation experiments.
- Statistical uncertainty quantification.
- Queueing-based infrastructure analysis.
- Fairness-aware mathematical optimization.
- Multi-objective energy scheduling.
- Reinforcement learning environment development.
- Adaptive battery control.
- Network resilience simulation.
- Hard-level dynamic programming.
- Exhaustive algorithm verification.
- Scientific visualization and reproducible research documentation.

## 27. Author

**Aditya Dhage**

Aspiring Data Scientist

B.Sc. Data Science

B. K. Birla College (Autonomous)

**Day 34 — Daily Data Science & DSA Challenge**

---

*Connecting predictive intelligence, algorithmic optimization and adaptive decision-making to investigate the future of sustainable electric mobility.*
