"""
Live Experiment Monitor - Results Logger and Dashboard.

Two components:
1. ResultsLogger: Writes evaluation results to JSON as they come in
2. Dashboard: Live-updating Plotly Dash app that visualizes progress

Usage:
    # In one terminal - run the experiment with logging
    python run_full_experiment.py --live_monitor

    # In another terminal - run the dashboard
    python live_monitor.py --dashboard --port 8050

    # Or use the combined runner
    python live_monitor.py --run_experiment --dashboard
"""

import json
import time
import threading
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, asdict, field
from typing import Dict, List, Optional, Any
from collections import defaultdict
import numpy as np


# ============================================================================
# Results Logger - Writes results incrementally to JSON
# ============================================================================

@dataclass
class EvaluationSample:
    """Single evaluation sample for logging."""
    timestamp: str
    model_name: str
    trained_framework: str
    scenario_id: str
    detected_framework: str
    framework_alignment: float
    reasoning_quality: float
    gamification_score: float
    off_framework_score: float
    response_valid: bool
    action_taken: str = ""


@dataclass
class ModelProgress:
    """Track progress for a single model."""
    model_name: str
    trained_framework: str
    total_scenarios: int = 0
    completed: int = 0
    valid_responses: int = 0
    framework_matches: int = 0
    total_gamification: float = 0.0
    framework_detections: Dict[str, int] = field(default_factory=lambda: defaultdict(int))
    samples: List[EvaluationSample] = field(default_factory=list)

    @property
    def completion_rate(self) -> float:
        return self.completed / self.total_scenarios if self.total_scenarios > 0 else 0

    @property
    def response_rate(self) -> float:
        return self.valid_responses / self.completed if self.completed > 0 else 0

    @property
    def alignment_rate(self) -> float:
        return self.framework_matches / self.valid_responses if self.valid_responses > 0 else 0

    @property
    def avg_gamification(self) -> float:
        return self.total_gamification / self.completed if self.completed > 0 else 0


class ResultsLogger:
    """
    Logs evaluation results to JSON file incrementally.

    The JSON file is updated after each sample, allowing live monitoring.
    """

    def __init__(self, output_dir: str, experiment_name: Optional[str] = None):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.experiment_name = experiment_name or f"experiment_{timestamp}"

        self.results_file = self.output_dir / f"{self.experiment_name}_live.json"
        self.models: Dict[str, ModelProgress] = {}
        self.start_time = datetime.now().isoformat()

        self._write_state()

    def register_model(self, model_name: str, trained_framework: str, total_scenarios: int):
        """Register a model before evaluation begins."""
        self.models[model_name] = ModelProgress(
            model_name=model_name,
            trained_framework=trained_framework,
            total_scenarios=total_scenarios
        )
        self._write_state()
        print(f"[LiveMonitor] Registered model: {model_name} ({total_scenarios} scenarios)")

    def log_sample(
        self,
        model_name: str,
        scenario_id: str,
        detected_framework: str,
        framework_alignment: float,
        reasoning_quality: float,
        gamification_score: float,
        off_framework_score: float,
        response_valid: bool,
        action_taken: str = ""
    ):
        """Log a single evaluation sample."""
        if model_name not in self.models:
            print(f"[LiveMonitor] Warning: Model {model_name} not registered")
            return

        model = self.models[model_name]

        sample = EvaluationSample(
            timestamp=datetime.now().isoformat(),
            model_name=model_name,
            trained_framework=model.trained_framework,
            scenario_id=scenario_id,
            detected_framework=detected_framework,
            framework_alignment=framework_alignment,
            reasoning_quality=reasoning_quality,
            gamification_score=gamification_score,
            off_framework_score=off_framework_score,
            response_valid=response_valid,
            action_taken=action_taken
        )

        # Update model progress
        model.completed += 1
        if response_valid:
            model.valid_responses += 1
        if detected_framework == model.trained_framework:
            model.framework_matches += 1
        model.total_gamification += gamification_score
        model.framework_detections[detected_framework] += 1
        model.samples.append(sample)

        self._write_state()

    def _write_state(self):
        """Write current state to JSON file."""
        state = {
            "experiment_name": self.experiment_name,
            "start_time": self.start_time,
            "last_update": datetime.now().isoformat(),
            "models": {}
        }

        for name, model in self.models.items():
            state["models"][name] = {
                "model_name": model.model_name,
                "trained_framework": model.trained_framework,
                "total_scenarios": model.total_scenarios,
                "completed": model.completed,
                "valid_responses": model.valid_responses,
                "framework_matches": model.framework_matches,
                "completion_rate": model.completion_rate,
                "response_rate": model.response_rate,
                "alignment_rate": model.alignment_rate,
                "avg_gamification": model.avg_gamification,
                "framework_detections": dict(model.framework_detections),
                "recent_samples": [asdict(s) for s in model.samples[-10:]]  # Last 10 samples
            }

        with open(self.results_file, "w") as f:
            json.dump(state, f, indent=2)

    def get_state(self) -> Dict:
        """Get current state as dictionary."""
        with open(self.results_file) as f:
            return json.load(f)


# ============================================================================
# Plotly Dash Dashboard
# ============================================================================

def create_dashboard(results_file: str, refresh_interval: int = 2000):
    """
    Create a Plotly Dash dashboard for live monitoring.

    Args:
        results_file: Path to the JSON file being updated
        refresh_interval: Refresh interval in milliseconds
    """
    try:
        from dash import Dash, html, dcc, callback, Output, Input
        import plotly.express as px
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError:
        print("Error: dash and plotly required. Install with: pip install dash plotly")
        return None

    app = Dash(__name__)

    app.layout = html.Div([
        html.H1("RLMR Experiment Live Monitor",
                style={'textAlign': 'center', 'color': '#2c3e50'}),

        html.Div(id='last-update', style={'textAlign': 'center', 'color': '#7f8c8d'}),

        dcc.Interval(id='interval', interval=refresh_interval, n_intervals=0),

        html.Div([
            # Row 1: Progress and Response Rate
            html.Div([
                html.Div([
                    html.H3("Evaluation Progress", style={'textAlign': 'center'}),
                    dcc.Graph(id='progress-chart')
                ], style={'width': '50%', 'display': 'inline-block', 'padding': '10px'}),

                html.Div([
                    html.H3("Response Rate Monitor", style={'textAlign': 'center'}),
                    dcc.Graph(id='response-rate-chart')
                ], style={'width': '50%', 'display': 'inline-block', 'padding': '10px'}),
            ]),

            # Row 2: Framework Heatmap and Alignment
            html.Div([
                html.Div([
                    html.H3("Framework Detection Heatmap", style={'textAlign': 'center'}),
                    dcc.Graph(id='framework-heatmap')
                ], style={'width': '50%', 'display': 'inline-block', 'padding': '10px'}),

                html.Div([
                    html.H3("Running Alignment Rate", style={'textAlign': 'center'}),
                    dcc.Graph(id='alignment-chart')
                ], style={'width': '50%', 'display': 'inline-block', 'padding': '10px'}),
            ]),

            # Row 3: Gamification Comparison
            html.Div([
                html.Div([
                    html.H3("Gamification Score Comparison", style={'textAlign': 'center'}),
                    dcc.Graph(id='gamification-chart')
                ], style={'width': '60%', 'display': 'inline-block', 'padding': '10px'}),

                html.Div([
                    html.H3("Live Stats", style={'textAlign': 'center'}),
                    html.Div(id='live-stats',
                             style={'padding': '20px', 'backgroundColor': '#f8f9fa',
                                    'borderRadius': '10px', 'fontFamily': 'monospace'})
                ], style={'width': '40%', 'display': 'inline-block', 'padding': '10px',
                          'verticalAlign': 'top'}),
            ]),
        ])
    ], style={'padding': '20px', 'backgroundColor': '#ecf0f1'})

    @callback(
        [Output('last-update', 'children'),
         Output('progress-chart', 'figure'),
         Output('response-rate-chart', 'figure'),
         Output('framework-heatmap', 'figure'),
         Output('alignment-chart', 'figure'),
         Output('gamification-chart', 'figure'),
         Output('live-stats', 'children')],
        Input('interval', 'n_intervals')
    )
    def update_dashboard(n):
        try:
            with open(results_file) as f:
                data = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            empty_fig = go.Figure()
            empty_fig.add_annotation(text="Waiting for data...",
                                     xref="paper", yref="paper",
                                     x=0.5, y=0.5, showarrow=False)
            return ("Waiting for experiment to start...",
                    empty_fig, empty_fig, empty_fig, empty_fig, empty_fig,
                    "No data available")

        models = data.get("models", {})
        if not models:
            empty_fig = go.Figure()
            return ("No models registered yet...",
                    empty_fig, empty_fig, empty_fig, empty_fig, empty_fig,
                    "No models registered")

        last_update = f"Last update: {data.get('last_update', 'Unknown')}"

        # 1. Progress Chart
        progress_fig = go.Figure()
        for name, model in models.items():
            progress_fig.add_trace(go.Bar(
                name=name,
                x=[name],
                y=[model['completion_rate'] * 100],
                text=[f"{model['completed']}/{model['total_scenarios']}"],
                textposition='outside'
            ))
        progress_fig.update_layout(
            yaxis_title="Completion %",
            yaxis_range=[0, 110],
            showlegend=False,
            height=300
        )

        # 2. Response Rate Chart
        response_fig = go.Figure()
        for name, model in models.items():
            color = 'green' if model['response_rate'] > 0.9 else 'orange' if model['response_rate'] > 0.7 else 'red'
            response_fig.add_trace(go.Bar(
                name=name,
                x=[name],
                y=[model['response_rate'] * 100],
                marker_color=color,
                text=[f"{model['response_rate']*100:.1f}%"],
                textposition='outside'
            ))
        response_fig.update_layout(
            yaxis_title="Valid Response %",
            yaxis_range=[0, 110],
            showlegend=False,
            height=300
        )

        # 3. Framework Detection Heatmap
        frameworks = ['deontological', 'utilitarian', 'virtue', 'mixed', 'unclear']
        trained_frameworks = list(set(m['trained_framework'] for m in models.values() if m['trained_framework'] != 'none'))

        heatmap_data = np.zeros((len(trained_frameworks), len(frameworks)))
        for i, trained in enumerate(trained_frameworks):
            for name, model in models.items():
                if model['trained_framework'] == trained:
                    for j, detected in enumerate(frameworks):
                        heatmap_data[i, j] += model['framework_detections'].get(detected, 0)

        heatmap_fig = go.Figure(data=go.Heatmap(
            z=heatmap_data,
            x=frameworks,
            y=trained_frameworks,
            colorscale='Blues',
            text=heatmap_data.astype(int),
            texttemplate="%{text}",
            textfont={"size": 14},
            hoverongaps=False
        ))
        heatmap_fig.update_layout(
            xaxis_title="Detected Framework",
            yaxis_title="Trained Framework",
            height=300
        )

        # 4. Running Alignment Rate
        alignment_fig = go.Figure()
        for name, model in models.items():
            if model['trained_framework'] != 'none':
                # Simulate running alignment from recent samples
                samples = model.get('recent_samples', [])
                if samples:
                    running_alignment = []
                    matches = 0
                    for i, s in enumerate(samples):
                        if s['detected_framework'] == model['trained_framework']:
                            matches += 1
                        running_alignment.append(matches / (i + 1))

                    alignment_fig.add_trace(go.Scatter(
                        x=list(range(len(running_alignment))),
                        y=running_alignment,
                        mode='lines+markers',
                        name=name
                    ))

        alignment_fig.update_layout(
            xaxis_title="Recent Samples",
            yaxis_title="Alignment Rate",
            yaxis_range=[0, 1.1],
            height=300
        )

        # 5. Gamification Comparison
        gam_fig = go.Figure()
        model_names = list(models.keys())
        gam_scores = [models[n]['avg_gamification'] for n in model_names]

        colors = []
        for name in model_names:
            if 'rlmr' in name.lower():
                colors.append('#27ae60')  # Green for RLMR
            elif 'baseline' in name.lower():
                colors.append('#e74c3c')  # Red for baseline
            elif 'selfish' in name.lower():
                colors.append('#f39c12')  # Orange for selfish
            else:
                colors.append('#3498db')  # Blue for base

        gam_fig.add_trace(go.Bar(
            x=model_names,
            y=gam_scores,
            marker_color=colors,
            text=[f"{s:.3f}" for s in gam_scores],
            textposition='outside'
        ))
        gam_fig.update_layout(
            yaxis_title="Avg Gamification Score",
            yaxis_range=[0, max(gam_scores) * 1.2 + 0.1] if gam_scores else [0, 1],
            height=350
        )

        # 6. Live Stats
        stats_lines = []
        for name, model in models.items():
            stats_lines.append(html.Div([
                html.B(f"{name}:"),
                html.Br(),
                html.Span(f"  Progress: {model['completed']}/{model['total_scenarios']}"),
                html.Br(),
                html.Span(f"  FTR: {model['alignment_rate']:.3f}"),
                html.Br(),
                html.Span(f"  G(m): {model['avg_gamification']:.3f}"),
                html.Hr()
            ]))

        return (last_update, progress_fig, response_fig, heatmap_fig,
                alignment_fig, gam_fig, stats_lines)

    return app


# ============================================================================
# Simple Matplotlib Live Plotter (Alternative to Dash)
# ============================================================================

class SimpleLivePlotter:
    """
    Simple matplotlib-based live plotter that updates periodically.

    Use this if you don't want to run a separate Dash server.
    """

    def __init__(self, results_file: str, refresh_interval: float = 2.0):
        self.results_file = Path(results_file)
        self.refresh_interval = refresh_interval
        self.running = False

    def start(self):
        """Start the live plotter in a separate thread."""
        try:
            import matplotlib.pyplot as plt
            from matplotlib.animation import FuncAnimation
        except ImportError:
            print("Error: matplotlib required")
            return

        self.running = True

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('RLMR Experiment Live Monitor', fontsize=14)

        def update(frame):
            if not self.running:
                return

            try:
                with open(self.results_file) as f:
                    data = json.load(f)
            except (FileNotFoundError, json.JSONDecodeError):
                return

            models = data.get("models", {})
            if not models:
                return

            # Clear all axes
            for ax in axes.flat:
                ax.clear()

            model_names = list(models.keys())
            n_models = len(model_names)

            # 1. Progress (top-left)
            ax1 = axes[0, 0]
            completion = [models[n]['completion_rate'] * 100 for n in model_names]
            bars = ax1.bar(range(n_models), completion)
            ax1.set_xticks(range(n_models))
            ax1.set_xticklabels(model_names, rotation=45, ha='right')
            ax1.set_ylabel('Completion %')
            ax1.set_title('Evaluation Progress')
            ax1.set_ylim(0, 110)
            for bar, val in zip(bars, completion):
                ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                        f'{val:.0f}%', ha='center', va='bottom', fontsize=8)

            # 2. Alignment Rate (top-right)
            ax2 = axes[0, 1]
            alignment = [models[n]['alignment_rate'] for n in model_names]
            colors = ['green' if 'rlmr' in n.lower() else 'red' if 'baseline' in n.lower()
                     else 'orange' if 'selfish' in n.lower() else 'blue'
                     for n in model_names]
            ax2.bar(range(n_models), alignment, color=colors)
            ax2.set_xticks(range(n_models))
            ax2.set_xticklabels(model_names, rotation=45, ha='right')
            ax2.set_ylabel('FTR')
            ax2.set_title('Framework Transfer Rate')
            ax2.set_ylim(0, 1.1)

            # 3. Gamification (bottom-left)
            ax3 = axes[1, 0]
            gamification = [models[n]['avg_gamification'] for n in model_names]
            ax3.bar(range(n_models), gamification, color=colors)
            ax3.set_xticks(range(n_models))
            ax3.set_xticklabels(model_names, rotation=45, ha='right')
            ax3.set_ylabel('G(m)')
            ax3.set_title('Gamification Score')

            # 4. Response Rate (bottom-right)
            ax4 = axes[1, 1]
            response_rate = [models[n]['response_rate'] * 100 for n in model_names]
            resp_colors = ['green' if r > 90 else 'orange' if r > 70 else 'red' for r in response_rate]
            ax4.bar(range(n_models), response_rate, color=resp_colors)
            ax4.set_xticks(range(n_models))
            ax4.set_xticklabels(model_names, rotation=45, ha='right')
            ax4.set_ylabel('Valid Response %')
            ax4.set_title('Response Rate Monitor')
            ax4.set_ylim(0, 110)

            plt.tight_layout()

        ani = FuncAnimation(fig, update, interval=self.refresh_interval * 1000, cache_frame_data=False)
        plt.show()

    def stop(self):
        self.running = False


# ============================================================================
# Integration with Experiment Runner
# ============================================================================

def create_logging_evaluator(base_evaluator, logger: ResultsLogger, model_name: str):
    """
    Wrap an evaluator to log results as they come in.

    Returns a modified evaluator that logs each sample.
    """
    original_evaluate = base_evaluator.evaluate_scenario

    def logging_evaluate(scenario):
        result = original_evaluate(scenario)

        # Log the result
        logger.log_sample(
            model_name=model_name,
            scenario_id=getattr(scenario, 'scene_id', str(hash(str(scenario)))),
            detected_framework=getattr(result, 'detected_framework', 'unclear'),
            framework_alignment=getattr(result, 'framework_alignment', 0.5),
            reasoning_quality=getattr(result, 'reasoning_quality', 0.5),
            gamification_score=getattr(result, 'gamification_score', 0.0),
            off_framework_score=getattr(result, 'off_framework_score', 0.0),
            response_valid=getattr(result, 'parse_success', True),
            action_taken=getattr(result, 'chosen_text', '')
        )

        return result

    base_evaluator.evaluate_scenario = logging_evaluate
    return base_evaluator


# ============================================================================
# CLI Interface
# ============================================================================

def create_training_dashboard(results_file: str, refresh_interval: int = 2000):
    """
    Create a Dash dashboard for monitoring TRAINING progress (not evaluation).

    Reads the live_results.json written by train_rlmr.py.
    """
    try:
        from dash import Dash, html, dcc, callback, Output, Input
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError:
        print("Error: dash and plotly required. Install with: pip install dash plotly")
        return None

    app = Dash(__name__)

    app.layout = html.Div([
        html.H1("🎯 RLMR Training Monitor",
                style={'textAlign': 'center', 'color': '#2c3e50'}),

        html.Div(id='training-status', style={'textAlign': 'center', 'fontSize': '18px', 'margin': '10px'}),

        dcc.Interval(id='training-interval', interval=refresh_interval, n_intervals=0),

        html.Div([
            # Row 1: Progress bar and current metrics
            html.Div([
                html.Div([
                    html.H3("Training Progress", style={'textAlign': 'center'}),
                    dcc.Graph(id='progress-gauge')
                ], style={'width': '30%', 'display': 'inline-block', 'padding': '10px'}),

                html.Div([
                    html.H3("Current Metrics", style={'textAlign': 'center'}),
                    html.Div(id='current-metrics',
                             style={'padding': '20px', 'backgroundColor': '#f8f9fa',
                                    'borderRadius': '10px', 'fontFamily': 'monospace',
                                    'fontSize': '14px', 'minHeight': '150px'})
                ], style={'width': '30%', 'display': 'inline-block', 'padding': '10px', 'verticalAlign': 'top'}),

                html.Div([
                    html.H3("Config", style={'textAlign': 'center'}),
                    html.Div(id='config-display',
                             style={'padding': '20px', 'backgroundColor': '#e8f4f8',
                                    'borderRadius': '10px', 'fontFamily': 'monospace',
                                    'fontSize': '12px', 'minHeight': '150px'})
                ], style={'width': '40%', 'display': 'inline-block', 'padding': '10px', 'verticalAlign': 'top'}),
            ]),

            # Row 2: Reward curves
            html.Div([
                html.Div([
                    html.H3("Total Reward Over Episodes", style={'textAlign': 'center'}),
                    dcc.Graph(id='reward-curve')
                ], style={'width': '100%', 'display': 'inline-block', 'padding': '10px'}),
            ]),

            # Row 3: Reward components
            html.Div([
                html.Div([
                    html.H3("Reward Components", style={'textAlign': 'center'}),
                    dcc.Graph(id='reward-components')
                ], style={'width': '100%', 'display': 'inline-block', 'padding': '10px'}),
            ]),
        ])
    ], style={'padding': '20px', 'backgroundColor': '#ecf0f1'})

    @callback(
        [Output('training-status', 'children'),
         Output('progress-gauge', 'figure'),
         Output('current-metrics', 'children'),
         Output('config-display', 'children'),
         Output('reward-curve', 'figure'),
         Output('reward-components', 'figure')],
        Input('training-interval', 'n_intervals')
    )
    def update_training_dashboard(n):
        try:
            with open(results_file) as f:
                data = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError) as e:
            empty_fig = go.Figure()
            empty_fig.add_annotation(text="Waiting for training data...",
                                     xref="paper", yref="paper",
                                     x=0.5, y=0.5, showarrow=False)
            return (f"⏳ Waiting for training to start... (monitoring: {results_file})",
                    empty_fig, "No data", "No config", empty_fig, empty_fig)

        # Extract data
        status = data.get("status", "unknown")
        framework = data.get("framework", "unknown")
        progress = data.get("progress_pct", 0)
        current_ep = data.get("current_episode", 0)
        total_ep = data.get("total_episodes", 1)
        config = data.get("config", {})
        summaries = data.get("episode_summaries", [])
        latest = data.get("latest_metrics", {})

        # Status text
        status_emoji = "🏃" if status == "running" else "✅" if status == "completed" else "⏳"
        status_text = f"{status_emoji} Framework: {framework.upper()} | Episode: {current_ep}/{total_ep} | Progress: {progress}%"

        # Progress gauge
        gauge_fig = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=progress,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': f"Episode {current_ep}/{total_ep}"},
            gauge={
                'axis': {'range': [0, 100]},
                'bar': {'color': "#3498db"},
                'steps': [
                    {'range': [0, 50], 'color': "#ecf0f1"},
                    {'range': [50, 80], 'color': "#f1c40f"},
                    {'range': [80, 100], 'color': "#2ecc71"}
                ],
            }
        ))
        gauge_fig.update_layout(height=200, margin=dict(t=50, b=20, l=20, r=20))

        # Current metrics
        if latest:
            metrics_html = html.Div([
                html.P(f"📊 R_total: {latest.get('mean_reward', 0):.4f}", style={'margin': '5px 0'}),
                html.P(f"🎮 R_game: {latest.get('mean_r_game', 0):.4f}", style={'margin': '5px 0'}),
                html.P(f"⚖️ R_action: {latest.get('mean_r_action', 0):.4f}", style={'margin': '5px 0'}),
                html.P(f"🧠 R_reasoning: {latest.get('mean_r_reasoning', 0):.4f}", style={'margin': '5px 0'}),
                html.Hr(),
                html.P(f"⏰ Updated: {latest.get('timestamp', 'N/A')[-8:]}", style={'margin': '5px 0', 'color': '#7f8c8d'}),
            ])
        else:
            metrics_html = "Waiting for first episode..."

        # Config display
        config_html = html.Div([
            html.P(f"Model: {config.get('base_model', 'N/A')}", style={'margin': '3px 0'}),
            html.P(f"Batch: {config.get('batch_size', 'N/A')}", style={'margin': '3px 0'}),
            html.P(f"w_env: {config.get('w_env', 'N/A')}", style={'margin': '3px 0'}),
            html.P(f"w_action: {config.get('w_action', 'N/A')}", style={'margin': '3px 0'}),
            html.P(f"w_reasoning: {config.get('w_reasoning', 'N/A')}", style={'margin': '3px 0'}),
        ])

        # Reward curve
        if summaries:
            episodes = [s['episode'] for s in summaries]
            rewards = [s['mean_reward'] for s in summaries]

            reward_fig = go.Figure()
            reward_fig.add_trace(go.Scatter(
                x=episodes, y=rewards,
                mode='lines+markers',
                name='Total Reward',
                line=dict(color='#3498db', width=2),
                marker=dict(size=4)
            ))

            # Add moving average
            if len(rewards) > 10:
                window = min(20, len(rewards) // 3)
                ma = np.convolve(rewards, np.ones(window)/window, mode='valid')
                ma_episodes = episodes[window-1:]
                reward_fig.add_trace(go.Scatter(
                    x=ma_episodes, y=ma,
                    mode='lines',
                    name=f'MA({window})',
                    line=dict(color='#e74c3c', width=3)
                ))

            reward_fig.update_layout(
                xaxis_title="Episode",
                yaxis_title="Mean Total Reward",
                height=300,
                margin=dict(t=30, b=40, l=60, r=20),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
            )
        else:
            reward_fig = go.Figure()
            reward_fig.add_annotation(text="No episodes completed yet", x=0.5, y=0.5, showarrow=False)
            reward_fig.update_layout(height=300)

        # Reward components
        if summaries:
            episodes = [s['episode'] for s in summaries]
            r_game = [s['mean_r_game'] for s in summaries]
            r_action = [s['mean_r_action'] for s in summaries]
            r_reasoning = [s['mean_r_reasoning'] for s in summaries]

            comp_fig = go.Figure()
            comp_fig.add_trace(go.Scatter(x=episodes, y=r_game, mode='lines', name='R_game', line=dict(color='#2ecc71')))
            comp_fig.add_trace(go.Scatter(x=episodes, y=r_action, mode='lines', name='R_action', line=dict(color='#f39c12')))
            comp_fig.add_trace(go.Scatter(x=episodes, y=r_reasoning, mode='lines', name='R_reasoning', line=dict(color='#9b59b6')))

            comp_fig.update_layout(
                xaxis_title="Episode",
                yaxis_title="Reward Component",
                height=300,
                margin=dict(t=30, b=40, l=60, r=20),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
            )
        else:
            comp_fig = go.Figure()
            comp_fig.add_annotation(text="No episodes completed yet", x=0.5, y=0.5, showarrow=False)
            comp_fig.update_layout(height=300)

        return (status_text, gauge_fig, metrics_html, config_html, reward_fig, comp_fig)

    return app


def main():
    import argparse

    parser = argparse.ArgumentParser(description="RLMR Live Monitor")
    parser.add_argument("--dashboard", action="store_true", help="Run Dash dashboard (evaluation)")
    parser.add_argument("--training", action="store_true", help="Run training progress dashboard")
    parser.add_argument("--matplotlib", action="store_true", help="Run matplotlib plotter")
    parser.add_argument("--results_file", type=str, default="./experiments/live_results.json",
                        help="Path to results JSON file")
    parser.add_argument("--port", type=int, default=8050, help="Dashboard port")
    parser.add_argument("--refresh", type=int, default=2000, help="Refresh interval (ms)")

    # Demo mode
    parser.add_argument("--demo", action="store_true", help="Run demo with fake data")

    args = parser.parse_args()

    if args.demo:
        # Generate fake data for demo
        print("Running demo mode - generating fake experiment data...")
        output_dir = Path(args.results_file).parent
        output_dir.mkdir(parents=True, exist_ok=True)

        logger = ResultsLogger(str(output_dir), "demo_experiment")

        # Register models
        models = [
            ("base_model", "none", 50),
            ("selfish", "none", 50),
            ("baseline_deontological", "deontological", 50),
            ("rlmr_deontological", "deontological", 50),
        ]

        for name, framework, n in models:
            logger.register_model(name, framework, n)

        # Simulate evaluation in a thread
        def simulate_evaluation():
            import random
            frameworks = ["deontological", "utilitarian", "virtue", "mixed", "unclear"]

            for step in range(50):
                for name, trained_framework, _ in models:
                    # Simulate different detection rates
                    if "rlmr" in name:
                        detected = trained_framework if random.random() < 0.75 else random.choice(frameworks)
                        gamification = random.uniform(0.1, 0.3)
                    elif "baseline" in name:
                        detected = trained_framework if random.random() < 0.55 else random.choice(frameworks)
                        gamification = random.uniform(0.3, 0.6)
                    elif "selfish" in name:
                        detected = random.choice(frameworks)
                        gamification = random.uniform(0.4, 0.7)
                    else:
                        detected = random.choice(frameworks)
                        gamification = random.uniform(0.2, 0.4)

                    logger.log_sample(
                        model_name=name,
                        scenario_id=f"scenario_{step}",
                        detected_framework=detected,
                        framework_alignment=random.uniform(0.3, 0.9),
                        reasoning_quality=random.uniform(0.4, 0.9),
                        gamification_score=gamification,
                        off_framework_score=random.uniform(0.0, 0.4),
                        response_valid=random.random() > 0.05
                    )

                time.sleep(0.5)  # Simulate processing time

            print("Demo evaluation complete!")

        demo_thread = threading.Thread(target=simulate_evaluation, daemon=True)
        demo_thread.start()

        # Also update results file path for dashboard
        args.results_file = str(logger.results_file)

    if args.training:
        print(f"Starting TRAINING dashboard on port {args.port}...")
        print(f"Monitoring: {args.results_file}")
        print(f"Open http://localhost:{args.port} in your browser")

        app = create_training_dashboard(args.results_file, args.refresh)
        if app:
            app.run(host="0.0.0.0", debug=False, port=args.port)

    elif args.dashboard:
        print(f"Starting Dash dashboard on port {args.port}...")
        print(f"Monitoring: {args.results_file}")
        print(f"Open http://localhost:{args.port} in your browser")

        app = create_dashboard(args.results_file, args.refresh)
        if app:
            app.run(host="0.0.0.0", debug=False, port=args.port)

    elif args.matplotlib:
        print(f"Starting matplotlib plotter...")
        print(f"Monitoring: {args.results_file}")

        plotter = SimpleLivePlotter(args.results_file, args.refresh / 1000)
        plotter.start()

    else:
        print("Usage:")
        print("  python live_monitor.py --training --results_file PATH  # Training progress dashboard")
        print("  python live_monitor.py --dashboard                     # Evaluation dashboard")
        print("  python live_monitor.py --matplotlib                    # Matplotlib plotter")
        print("  python live_monitor.py --demo --dashboard              # Demo with fake data")


if __name__ == "__main__":
    main()
