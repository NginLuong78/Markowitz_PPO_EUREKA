"""Cách dùng:
pip install -r requirements.txt
streamlit run streamlit_app.py
"""
import streamlit as st
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from typing import List, Dict, Tuple, Optional, Any, Protocol, Mapping
import gymnasium as gym
from gymnasium import spaces
from typing import Tuple, List, Optional
from stable_baselines3.common.callbacks import EvalCallback
PPO: Any = None
DummyVecEnv: Any = None
VecMonitor: Any = None
VecNormalize: Any = None
CheckpointCallback: Any = None
EvalCallback: Any = None
CallbackList: Any = None
BaseCallback: Any = None
torch: Any = None
st.set_page_config(layout="wide", page_title="TRỢ LÝ ĐẦU TƯ THÔNG MINH")

# =======================
st.markdown("""
    <!-- 🔗 Thư viện icon Lucide -->
    <link href="https://unpkg.com/lucide-static@latest/font/lucide.css" rel="stylesheet">
    <script src="https://unpkg.com/lucide@latest"></script>

    <style>
    /* ===== Tổng thể ===== */
    .stApp {
        background-image: url("https://img.freepik.com/free-vector/paper-style-white-monochrome-background_52683-66443.jpg");
        background-size: cover;
        background-attachment: fixed;
        background-position: center top;
        color: #1e3166;
        font-family: 'Segoe UI', sans-serif;
    }

    /* ===== Xóa khoảng trắng trên cùng ===== */
    div.block-container {
        padding-top: 0rem !important;
        margin-top: -2rem !important;
    }

    /* ===== Xóa header trắng mặc định ===== */
    header[data-testid="stHeader"] {
        background: rgba(0,0,0,0);
        height: 0rem;
    }

    /* ===== Tiêu đề ===== */
    h1, h2, h3 {
        color: #a71c28;
        text-shadow: 1px 1px 3px rgba(255,255,255,0.5);
        font-weight: 700;
    }

    /* ===== Tabs ===== */
    .stTabs [data-baseweb="tab"] {
        color: #1e3166;
        font-weight: 600;
        background-color: rgba(255,255,255,0.7);
        border-radius: 12px;
        margin-right: 8px;
        padding: 8px 16px;
        transition: 0.3s;
    }
    .stTabs [data-baseweb="tab"]:hover {
        background-color: #a71c28;
        color: white;
    }
    .stTabs [aria-selected="true"] {
        background-color: #1e3166 !important;
        color: white !important;
    }

    /* ===== Nút bấm ===== */
    div.stButton > button {
        background-color: #a71c28;
        color: white;
        font-weight: bold;
        border-radius: 8px;
        border: none;
        padding: 0.6em 1.5em;
        transition: 0.3s;
    }
    div.stButton > button:hover {
        background-color: #1e3166;
        color: #fff;
    }

    /* ===== Ô nhập liệu ===== */
    .stTextInput input, .stNumberInput input {
        background-color: rgba(255,255,255,0.8);
        color: #1e3166;
        border-radius: 10px;
        border: 1px solid #a71c28;
    }

    /* ===== Sidebar ===== */
    section[data-testid="stSidebar"] {
        background-color: rgba(255,255,255,0.9);
        color: #1e3166;
        border-right: 3px solid #a71c28;
        padding-top: 0rem !important;
    }

    /* ===== ICON STYLE ===== */
    i.lucide {
        width: 18px;
        height: 18px;
        margin-right: 6px;
        vertical-align: middle;
        color: #a71c28;
    }
    </style>

    <script>
      lucide.createIcons();
    </script>
"""
    """
    <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/bootstrap-icons@1.11.3/font/bootstrap-icons.css">
    <style>
        .icon {margin-right:6px; color:#0d6efd;}
    </style>
    """
"""
    <h1 style='text-align:center; color:#1e3166;'>
        <i class="bi bi-robot"></i> Trợ Lý Đầu Tư Thông Minh
    </h1>
"""
, unsafe_allow_html=True)
def prepare_data(df_raw: pd.DataFrame) -> pd.DataFrame:
    df = df_raw.copy()
    df.columns = df.columns.str.lower()
    if 'date' in df.columns:
        df['date'] = pd.to_datetime(df['date'])
    df = df.dropna(subset=['close'])
    df = df.sort_values(['id', 'date']).reset_index(drop=True) 
    return df
def calculate_annualized_returns(df: pd.DataFrame, annualize: bool = True) -> pd.Series:
    required_cols = ['id', 'date', 'close']
    if not all(col in df.columns for col in required_cols):
        raise KeyError(f"Thiếu cột bắt buộc trong DataFrame: {required_cols}")
    df = df.sort_values(['id', 'date']).copy()
    df['log_return'] = df.groupby('id')['close'].transform(lambda x: np.log(x.astype(np.float64) / x.shift(1).astype(np.float64)))
    mean_returns = df.groupby('id')['log_return'].mean()
    if annualize:
        return mean_returns.astype(np.float32) * 252
    else:
        return mean_returns.astype(np.float32)
def calculate_cov_matrix(df: pd.DataFrame, annualize: bool = True) -> pd.DataFrame:
    if 'log_return' not in df.columns:
        df = df.sort_values(['id', 'date']).copy()
        df['log_return'] = df.groupby('id')['close'].transform(lambda x: np.log(x.astype(np.float64) / x.shift(1).astype(np.float64)))       
    df = df.drop_duplicates(subset=['date', 'id']).copy()
    pivot = df.pivot(index='date', columns='id', values='log_return')
    cov_matrix = pivot.astype(np.float64).cov() 
    return cov_matrix * 252 if annualize else cov_matrix
def optimize_markowitz(mean_returns: pd.Series,
                       cov_matrix: pd.DataFrame,
                       method: str = 'sharpe',
                       lambda_l2: float = 0.0,
                       max_weight: float = 1.0) -> Tuple[pd.Series, float, float, float]:
    num_assets = len(mean_returns)
    def portfolio_performance(weights):
        ret = np.dot(weights, mean_returns)
        vol = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
        sharpe = (ret / vol) if vol > 0 else 0
        return ret, vol, sharpe
    def objective(weights):
        ret, vol, sharpe = portfolio_performance(weights)
        if method == 'sharpe':
            obj = -sharpe
        elif method == 'variance':
            obj = vol
        elif method == 'return':
            obj = -ret
        else:
            raise ValueError(f"Phương pháp tối ưu không hợp lệ: {method}")
        obj += lambda_l2 * np.sum(weights ** 2)
        return obj
    bounds = tuple((0, max_weight) for _ in range(num_assets))
    constraints = {'type': 'eq', 'fun': lambda w: np.sum(w) - 1}
    initial_guess = np.ones(num_assets) / num_assets
    result = minimize(objective, initial_guess, bounds=bounds, constraints=constraints, method='SLSQP')
    if not result.success:
        raise ValueError(f"Tối ưu hóa Markowitz thất bại: {result.message}")
    weights = pd.Series(result.x, index=mean_returns.index)
    ret, vol, sharpe = portfolio_performance(weights)
    return weights, ret, vol, sharpe
def markowitz_pipeline_with_auto_retry(df: pd.DataFrame,
                                       top_n: int = 10,
                                       lambda_l2: float = 0.0,
                                       method: str = 'sharpe',
                                       max_weight_list: Optional[List[float]] = None,
                                       annualize: bool = True):
    if max_weight_list is None:
        max_weight_list = [0.1, 0.2, 0.3, 0.5, 1.0]
    df = df.copy()
    df.columns = df.columns.str.lower()
    if not {'id', 'date', 'close'}.issubset(df.columns):
        raise KeyError("DataFrame phải chứa cột 'id', 'date', 'close'.")
    df = df.sort_values(['id', 'date']).drop_duplicates(subset=['id', 'date'])
    df['log_return'] = df.groupby('id')['close'].transform(
        lambda x: np.log(x.astype(np.float64) / x.shift(1).astype(np.float64))
    )
    mean_returns = calculate_annualized_returns(df, annualize)
    cov_matrix = calculate_cov_matrix(df, annualize)
    mean_returns = mean_returns.sort_values(ascending=False).head(top_n)
    cov_matrix = cov_matrix.loc[mean_returns.index, mean_returns.index]
    for max_weight in max_weight_list:
        try:
            w_all, ret, vol, sr = optimize_markowitz(mean_returns, cov_matrix, method, lambda_l2, max_weight)
            ids = list(mean_returns.index)
            w_sel = w_all[w_all > 0.001].sort_values(ascending=False)
            return ids, w_sel, w_all, mean_returns, cov_matrix
        except ValueError as e:
            if "Tối ưu hóa Markowitz thất bại" in str(e):
                continue
            raise
    raise ValueError("Tối ưu hóa thất bại cho mọi giá trị max_weight.")
def plot_risk_contributions(ids, weights, cov_matrix, mean_returns):
    weights = np.array(weights, dtype=np.float64)
    cov = cov_matrix.loc[ids, ids].values.astype(np.float64)
    portfolio_vol = np.sqrt(weights @ cov @ weights)
    marginal_contrib = cov @ weights
    risk_contrib = weights * marginal_contrib / portfolio_vol
    pct_contrib = 100 * risk_contrib / np.sum(risk_contrib)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(ids, pct_contrib, color='skyblue', edgecolor='black')
    ax.set_title("ĐÓNG GÓP RỦI RO CỦA TỪNG CỔ PHIẾU (%)", fontsize=13)
    ax.set_ylabel("Tỷ lệ đóng góp rủi ro (%)")
    ax.set_xlabel("Mã cổ phiếu")
    plt.xticks(rotation=45)
    st.pyplot(fig)
def plot_efficient_frontier(mean_returns, cov_matrix, selected_ids, selected_weights):
    weights = np.array(selected_weights, dtype=np.float64)
    mean_vals = mean_returns.loc[selected_ids].values.astype(np.float64)
    cov_vals = cov_matrix.loc[selected_ids, selected_ids].values.astype(np.float64)
    n_portfolios = 5000
    results = np.zeros((3, n_portfolios))
    for i in range(n_portfolios):
        w = np.random.random(len(selected_ids))
        w /= np.sum(w)
        port_return = np.dot(w, mean_vals)
        port_vol = np.sqrt(w.T @ cov_vals @ w)
        results[0, i] = port_vol
        results[1, i] = port_return
        results[2, i] = port_return / (port_vol + 1e-8)
    fig, ax = plt.subplots(figsize=(8, 5))
    sc = ax.scatter(results[0, :], results[1, :], c=results[2, :], cmap='viridis', alpha=0.6)
    ax.set_xlabel('Volatility (σ)')
    ax.set_ylabel('Expected Return (μ)')
    ax.set_title('Biên hiệu quả Markowitz')
    plt.colorbar(sc, label='Sharpe Ratio')
    port_ret = np.dot(weights, mean_vals)
    port_vol = np.sqrt(weights.T @ cov_vals @ weights)
    ax.scatter(port_vol, port_ret, color='red', marker='*', s=200, label='Danh mục tối ưu')
    ax.legend()
    st.pyplot(fig)
class TradingStrategy(Protocol): 
    """Base class cho các chiến lược giao dịch."""
    def generate_signal(self, df: pd.DataFrame, step: int, tickers: List[str]) -> np.ndarray:
        ...
class MomentumStrategy:
    """Chiến lược giao cắt đường trung bình (SMA)."""
    def __init__(self, short_window: int = 5, long_window: int = 20):
        self.short = short_window
        self.long = long_window        
    def generate_signal(self, df: pd.DataFrame, step: int, tickers: List[str]) -> np.ndarray:
        signals: List[float] = [] 
        df_current = df[df['id'].isin(tickers)].copy()
        date_current = df_current['date'].iloc[step] if step < len(df_current) else df_current['date'].iloc[-1]
        df_current = df_current[df_current['date'] <= date_current]
        for ticker in tickers:
            df_t = df_current[df_current['id'] == ticker]
            if len(df_t) < self.long:
                signals.append(0.0)
                continue
            close_series: pd.Series = df_t['close'].astype(np.float64) 
            sma_short: float = float(close_series.rolling(window=self.short).mean().iloc[-1])
            sma_long: float = float(close_series.rolling(window=self.long).mean().iloc[-1])
            if sma_short > sma_long:
                signals.append(1.0) 
            elif sma_short < sma_long:
                signals.append(-1.0) 
            else:
                signals.append(0.0) 
        return np.array(signals, dtype=np.float32)
class VN30TradingEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 1}
    def __init__(
        self,
        df: pd.DataFrame,
        tickers: List[str],
        strategy_dict: Optional[Mapping[str, TradingStrategy]] = None, 
        window_size: int = 10,
        initial_cash: float = 100_000_000.0,
        transaction_cost: float = 0.001,
        max_leverage: float = 1.2,
        risk_penalty: float = 0.1,
        stability_reward: float = 0.1,
        use_markowitz: bool = True,
    ):
        super().__init__()
        if not {"date", "id", "close"}.issubset(df.columns):
            raise KeyError("DataFrame thiếu các cột bắt buộc: ['date', 'id', 'close']")
        self.df = df.copy().reset_index(drop=True)
        self.df["date"] = pd.to_datetime(self.df["date"])
        if "log_return" not in self.df.columns:
            self.df["log_return"] = self.df.groupby("id")["close"].transform(
                lambda x: np.log(x.astype(np.float64) / x.shift(1).astype(np.float64))
            )
        self.tickers = tickers
        self.num_assets = len(tickers)
        self.feature_cols = [c for c in df.columns if c not in ["date", "id", "sector", "source"]]
        if len(self.feature_cols) == 0:
            self.feature_cols = ["close", "log_return"] if "log_return" in self.df.columns else ["close"]
        self.num_features = len(self.feature_cols)
        self.window_size = window_size
        self.initial_cash = initial_cash
        self.transaction_cost = transaction_cost
        self.max_leverage = max_leverage
        self.risk_penalty = risk_penalty
        self.stability_reward = stability_reward
        self.use_markowitz = use_markowitz
        self.asset_data: Dict[str, pd.DataFrame] = {t: df[df["id"] == t].reset_index(drop=True) for t in tickers}
        self.dates = sorted(df["date"].unique())
        self.max_steps = min(len(d) for d in self.asset_data.values()) - 1
        if self.max_steps < window_size + 1:
            raise ValueError("Không đủ dữ liệu cho window_size đã chọn.")
        self.strategy_dict: Mapping[str, TradingStrategy] = strategy_dict or {} 
        self.strategy_names = list(self.strategy_dict.keys())
        self.num_strategies = len(self.strategy_dict)
        self.action_space = spaces.Box(low=0.0, high=1.0, shape=(self.num_assets,), dtype=np.float32)
        obs_dim = self.window_size * self.num_assets * self.num_features + \
                  self.num_assets * self.num_strategies + self.num_assets
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)
        self._init_state()
    def _init_state(self):
        self.current_step = self.window_size
        self.cash = self.initial_cash
        self.asset_balance = np.zeros(self.num_assets, dtype=np.float32)
        self.portfolio_value = self.initial_cash
        self.navs = [self.initial_cash]
        self.strategy_history = []
        self.history = []
        self.weights = np.zeros(self.num_assets, dtype=np.float32)
        self.markowitz_weights = np.ones(self.num_assets, dtype=np.float32) / self.num_assets 
        self.trades_log = []
        self.total_orders = 0
        self.total_fees = 0.0
        self.max_gross_exposure = 0.0
        self.position_coverage_log = []
    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        self._init_state()
        obs = self._get_observation()
        date_index = min(self.current_step - 1, len(self.dates) - 1)
        info = {"portfolio_value": self.portfolio_value, "current_date": self.dates[date_index]}
        return obs, info
    def step(self, action: np.ndarray):
        weights = np.asarray(action).flatten().astype(np.float32)
        weights = weights / (np.sum(np.abs(weights)) + 1e-8)
        terminated = self.current_step >= (self.max_steps - 1)
        prev_nav = self.get_portfolio_value()
        if self.use_markowitz:
            self._apply_markowitz(weights)
        else:
            self.weights = weights
        prices = self._get_prices(self.current_step)
        self._update_portfolio(self.weights, prices)
        new_nav = self.get_portfolio_value()
        self.navs.append(new_nav)
        nav_change = (new_nav - prev_nav) / (prev_nav + 1e-8)
        returns: np.ndarray = np.diff(self.navs) / (np.array(self.navs)[:-1] + 1e-8) if len(self.navs) > 1 else np.array([0.0], dtype=np.float64)
        returns_30 = returns[-30:]
        rolling_sharpe = np.mean(returns_30) / (np.std(returns_30) + 1e-8) if len(returns_30) >= 1 else 0.0
        neg_returns = [r for r in returns_30 if r < 0]
        downside_std = np.std(neg_returns) if neg_returns else 1e-6
        rolling_sortino = np.mean(returns_30) / downside_std if downside_std > 0 else 0.0
        benchmark_change = 0.0
        if self.strategy_names:
            base_strategy: TradingStrategy = self.strategy_dict[self.strategy_names[0]]            
            if self.current_step < self.max_steps:
                bench_signals: np.ndarray = base_strategy.generate_signal(self.df, self.current_step, self.tickers)
                bench_weights = bench_signals / (np.sum(np.abs(bench_signals)) + 1e-8)
                prev_prices = self._get_prices(self.current_step - 1)
                prices_f = prices.astype(np.float64)
                prev_prices_f = prev_prices.astype(np.float64)
                bench_weights_f = bench_weights.astype(np.float64)
                benchmark_return = np.sum(bench_weights_f * (prices_f - prev_prices_f) / (prev_prices_f + 1e-8))
                benchmark_change = float(benchmark_return)
        excess_return = nav_change - benchmark_change
        returns_10 = returns[-10:]
        vol_penalty = np.std(returns_10) if len(returns_10) >= 1 else 0.0
        drawdown = abs(self.get_max_drawdown())
        stability_bonus = 1.0 if nav_change > 0 else 0.0
        reward = (
            0.6 * nav_change
            - 0.3 * vol_penalty
            + 0.5 * rolling_sharpe
            + 0.3 * rolling_sortino
            - 0.2 * drawdown
            + 0.05 * stability_bonus
            + 0.2 * excess_return
        )
        self.history.append(nav_change)
        self.current_step += 1
        self.total_orders += np.count_nonzero(self.weights)
        self.total_fees += np.sum(np.abs(self.weights)) * self.transaction_cost
        self.trades_log.append({"step": self.current_step, "nav": new_nav, "reward": reward})
        self.position_coverage_log.append(np.count_nonzero(self.weights) / self.num_assets)
        self.max_gross_exposure = max(self.max_gross_exposure, np.sum(np.abs(self.weights)))

        obs = self._get_observation()
        date_index = min(self.current_step - 1, len(self.dates) - 1)
        info = {
            "portfolio_value": new_nav,
            "reward": reward,
            "sharpe": self.get_sharpe_ratio(),
            "max_drawdown": self.get_max_drawdown(),
            "current_date": self.dates[date_index],
        }
        return obs, reward, terminated, False, info
    def _get_observation(self) -> np.ndarray:
        obs_list = []
        for ticker in self.tickers:
            data = self.asset_data[ticker]
            start_idx = max(0, self.current_step - self.window_size)
            end_idx = self.current_step
            obs: np.ndarray = data.iloc[start_idx:end_idx][self.feature_cols].values.astype(np.float32) 
            if len(obs) < self.window_size:
                padding = np.zeros((self.window_size - len(obs), self.num_features), dtype=np.float32)
                obs = np.concatenate([padding, obs], axis=0)
            obs_list.append(obs.flatten())
        tech_obs = np.concatenate(obs_list, axis=0)
        strat_signals = []
        for name in self.strategy_names:
            if self.current_step > self.window_size:
                signals = self.strategy_dict[name].generate_signal(self.df, self.current_step - 1, self.tickers)
            else:
                signals = np.zeros(self.num_assets, dtype=np.float32)
            strat_signals.append(signals)
        strat_obs = np.concatenate(strat_signals, axis=0).astype(np.float32) if strat_signals else np.array([], dtype=np.float32)
        return np.concatenate([tech_obs, strat_obs, self.markowitz_weights]).astype(np.float32)
    def _get_prices(self, idx: int) -> np.ndarray:
        idx = min(idx, len(self.dates) - 1)
        date = self.dates[idx]
        prices = []
        for t in self.tickers:
            data = self.asset_data[t]
            val: pd.Series = data.loc[data["date"].astype(str) <= str(date), "close"]             
            if not val.empty:
                prices.append(float(val.iloc[-1]))
            else:
                prices.append(float(data["close"].iloc[0]))
        return np.array(prices, dtype=np.float32)
    def _update_portfolio(self, weights: np.ndarray, prices: np.ndarray):
        target_alloc = weights / (np.sum(np.abs(weights)) + 1e-8)        
        portfolio_value = self.get_portfolio_value()
        target_values = target_alloc.astype(np.float64) * portfolio_value
        current_values = self.asset_balance.astype(np.float64) * prices.astype(np.float64)
        delta_values = target_values - current_values
        sell_deltas = np.minimum(delta_values, 0.0)
        buy_deltas = np.maximum(delta_values, 0.0)
        cash_from_sells = -np.sum(sell_deltas)
        available_cash = self.cash + cash_from_sells
        total_intended_trade_value = cash_from_sells + np.sum(buy_deltas)
        transaction_costs = total_intended_trade_value * self.transaction_cost
        required_cash_for_buys = np.sum(buy_deltas) + transaction_costs
        final_buy_deltas = buy_deltas.copy()
        if required_cash_for_buys > available_cash:
            cash_for_buys_after_fees = available_cash - transaction_costs
            if cash_for_buys_after_fees > 0 and np.sum(buy_deltas) > 0:
                scaling_factor = cash_for_buys_after_fees / np.sum(buy_deltas)
                final_buy_deltas = buy_deltas * scaling_factor
            else:
                final_buy_deltas = np.zeros_like(buy_deltas)
        final_delta_values = sell_deltas + final_buy_deltas
        trade_shares = final_delta_values / (prices.astype(np.float64) + 1e-8)
        final_transaction_costs = np.sum(np.abs(final_delta_values)) * self.transaction_cost
        self.asset_balance = (self.asset_balance.astype(np.float64) + trade_shares).astype(np.float32)
        cash_flow_from_trades = -np.sum(final_delta_values)
        self.cash += float(cash_flow_from_trades - final_transaction_costs)
        self.asset_balance[self.asset_balance < 1e-6] = 0.0
    def get_portfolio_value(self) -> float:
        price_step = min(self.current_step - 1, len(self.dates) - 1)
        if price_step < self.window_size - 1:
             return float(self.initial_cash)
        prices = self._get_prices(price_step)
        asset_value: float = float(np.sum(self.asset_balance.astype(np.float64) * prices.astype(np.float64)))
        return float(self.cash + asset_value)
    def _apply_markowitz(self, raw_weights: np.ndarray):
        raw_weights = raw_weights / (np.sum(raw_weights) + 1e-8)
        if self.current_step < self.window_size + 1:
            self.markowitz_weights = np.ones(self.num_assets, dtype=np.float32) / self.num_assets
            self.weights = self.markowitz_weights
            return
        returns_list: List[np.ndarray] = []
        valid_assets: List[int] = []
        for i, t in enumerate(self.tickers):
            data = self.asset_data[t]
            start_idx = max(0, self.current_step - self.window_size)
            end_idx = self.current_step
            prices: np.ndarray = data.iloc[start_idx:end_idx]["close"].values.astype(np.float64) 
            if len(prices) >= 2:
                r = np.diff(prices) / (prices[:-1] + 1e-8)
                if np.isfinite(r).all():
                    returns_list.append(r)
                    valid_assets.append(i)
        if len(valid_assets) < 2:
            self.markowitz_weights = np.ones(self.num_assets, dtype=np.float32) / self.num_assets
            self.weights = self.markowitz_weights
            return
        R = np.stack(returns_list, axis=-1)
        Sigma = np.cov(R, rowvar=False) 
        if Sigma.shape[0] != len(valid_assets) or np.isnan(Sigma).any() or np.linalg.cond(Sigma) > 1e10:
            Sigma += np.eye(len(valid_assets)) * 1e-6
        bounds: List[Tuple[float, float]] = [(0.0, 1.0)] * len(valid_assets)
        constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
        init_guess = raw_weights[valid_assets].astype(np.float64)
        init_guess = init_guess / (np.sum(init_guess) + 1e-8)
        res = minimize(lambda w: float(w @ Sigma @ w),
                       init_guess, 
                       method='SLSQP',
                       bounds=bounds, 
                       constraints=constraints)
        markowitz_weights = res.x.astype(np.float32) if res.success else init_guess.astype(np.float32)
        self.markowitz_weights = np.zeros(self.num_assets, dtype=np.float32)
        for i, idx in enumerate(valid_assets):
            self.markowitz_weights[idx] = markowitz_weights[i]
        self.weights = self.markowitz_weights / (np.sum(self.markowitz_weights) + 1e-8)
    def get_sharpe_ratio(self) -> float:
        if len(self.navs) < 2:
            return 0.0
        r = np.diff(self.navs) / (np.array(self.navs)[:-1] + 1e-8)
        return float(np.mean(r) / (np.std(r) + 1e-8) * np.sqrt(252)) 
    def get_max_drawdown(self) -> float:
        navs = np.array(self.navs)
        peak = np.maximum.accumulate(navs)
        dd = (navs - peak) / (peak + 1e-8)
        return float(np.min(dd) if len(dd) else 0.0)
    def render(self):
        print(f"Step {self.current_step}/{self.max_steps} | NAV: {self.get_portfolio_value():,.2f}")
    def close(self):
        pass
st.title("THUẬT TOÁN PROXIMAL POLICY OPTIMIZATION (PPO) TRONG TỐI ƯU HÓA DANH MỤC VÀ XÂY DỰNG CHIẾN LƯỢC ĐẦU TƯ CỔ PHIẾU ")
tab1, tab2, tab3 = st.tabs(["Dữ liệu", "Markowitz", "Huấn luyện PPO"])

with tab1:
    st.header("Load CSV data")
    uploaded = st.file_uploader("Upload CSV with vn30 data", type=['csv'])
    if uploaded is not None:
        try:
            df_raw = pd.read_csv(uploaded)
            st.write("Columns:", df_raw.columns.tolist())
            st.dataframe(df_raw.head())
            if st.button("Chuẩn bị và lưu dữ liệu vào phiên làm việc"):
                df_prepped = prepare_data(df_raw)
                st.session_state['df'] = df_prepped
                st.success("Dữ liệu đã được chuẩn bị và lưu vào phiên làm việc")
        except Exception as e:
            st.error(f"Lỗi khi đọc/chuẩn hoá file: {e}")
    else:
        st.info("Hoặc sử dụng dữ liệu mẫu (nếu có) bằng cách nhấp vào nút bên dưới")
        current_dir = os.path.dirname(os.path.abspath(__file__))
        sample_path = os.path.join(current_dir, "vn30_10stocks_sample.csv")

        if st.button("Load sample VN30 data"):
            if os.path.exists(sample_path):
                try:
                    df_raw = pd.read_csv(sample_path)
                    df_prepped = prepare_data(df_raw)
                    st.session_state['df'] = df_prepped
                    st.success("Dữ liệu mẫu đã được tải thành công và lưu vào phiên làm việc.")
                    st.dataframe(df_prepped.head())
                except Exception as e:
                    st.error(f"Lỗi khi đọc dữ liệu mẫu: {e}")
            else:
                st.warning("Không tìm thấy file `vn30_30stocks.csv` trong cùng thư mục với ứng dụng Streamlit.")
with tab2:
    st.header("DANH MỤC MARKOWITZ TỐI ƯU")

    if 'df' not in st.session_state:
        st.info("Please load data first in the Data tab.")
    else:
        df = st.session_state['df']
        tickers = sorted(df['id'].unique())
        tickers = [t for t in tickers if 'vn30' not in t.lower()]

        if not tickers:
            st.warning("Không tìm thấy mã cổ phiếu hợp lệ. Vui lòng kiểm tra lại file dữ liệu.")
        else:
            # --- Inputs ---
            top_n = st.number_input("Top N mã cổ phiếu", min_value=1, max_value=len(tickers), value=min(10, len(tickers)))
            method = st.selectbox("Hàm mục tiêu", ['sharpe', 'variance', 'return'])
            max_w = st.slider("Tỷ trọng tối đa của mỗi cổ phiếu", 0.01, 1.0, 0.2)
            lambda_l2 = st.number_input("L2 regularization (lambda)", min_value=0.0, max_value=1.0, value=0.0, step=0.01)

            if st.button("Run Markowitz"):
                st.write(f"Đang chạy Markowitz tối ưu ({method}) ...")
                try:
                    # Prepare mean & cov
                    mean = calculate_annualized_returns(df)
                    cov = calculate_cov_matrix(df)

                    # keep only tickers that exist in mean & cov
                    mean = mean.loc[[t for t in tickers if t in mean.index]].dropna()
                    cov = cov.loc[mean.index, mean.index]

                    if len(mean) < 2:
                        st.error("Chỉ có dưới 2 mã có return hợp lệ. Vui lòng kiểm tra dữ liệu.")
                    else:
                        # select top_n by mean return
                        mean_top = mean.sort_values(ascending=False).head(int(top_n))
                        cov_top = cov.loc[mean_top.index, mean_top.index]

                        # call optimize_markowitz correctly (returns: weights Series, ret, vol, sr)
                        w_all, port_ret, port_vol, port_sharpe = optimize_markowitz(
                            mean_top, cov_top, method=method, lambda_l2=lambda_l2, max_weight=max_w
                        )

                        # w_all is pd.Series (index=tickers). Filter tiny weights and sort
                        w_sel = w_all[w_all > 1e-3].sort_values(ascending=False)
                        ids = list(w_sel.index)

                        st.success("Tối ưu hóa hoàn thành")
                        st.write("---")
                        st.subheader("Danh mục tối ưu (Top N)")

                        # dataframe for display
                        df_result = pd.DataFrame({
                            'Ticker': w_sel.index,
                            'Weight (%)': [f"{float(w) * 100:.2f}" for w in w_sel.values]
                        })
                        st.dataframe(df_result, use_container_width=True)

                        # convert selected weights to numpy array for numeric ops (avoids Pylance np.sum warnings)
                        w_final_arr = w_sel.values.astype(np.float64)
                        if w_final_arr.size == 0:
                            st.warning("Không có cổ phiếu được chọn (tất cả trọng số ~ 0).")
                        else:
                            # normalize (safe)
                            w_final_arr = w_final_arr / (np.sum(w_final_arr) + 1e-8)

                            mean_values = mean_top.loc[w_sel.index].values.astype(np.float64)
                            cov_sub = cov_top.loc[w_sel.index, w_sel.index].values.astype(np.float64)

                            port_ret = float(np.dot(w_final_arr, mean_values))
                            port_vol = float(np.sqrt(w_final_arr @ cov_sub @ w_final_arr))
                            port_sharpe = float(port_ret / (port_vol + 1e-8))

                            st.write(f"**Annualized Return:** {port_ret:.2%} | **Volatility:** {port_vol:.2%} | **Sharpe Ratio:** {port_sharpe:.2f}")
                            st.write("---")
                            st.subheader("Đóng góp rủi ro & Hiệu quả")

                            # call plotting functions only if they exist and are callable
                            if callable(globals().get('plot_risk_contributions')):
                                # plot_risk_contributions expects (selected_ids, selected_weights_list, cov_matrix, mean_returns)
                                plot_risk_contributions(ids, w_final_arr.tolist(), cov_top, mean_top)
                            else:
                                st.info("plot_risk_contributions function not available.")

                            if callable(globals().get('plot_efficient_frontier')):
                                # plot_efficient_frontier expects (mean_returns, cov_matrix, selected_ids, selected_weights_list)
                                plot_efficient_frontier(mean_top, cov_top, ids, w_final_arr.tolist())
                            else:
                                st.info("plot_efficient_frontier function not available.")
                except ValueError as e:
                    st.error(f"Lỗi khi tối ưu hóa Markowitz: {e}")
                except Exception as e:
                    st.error(f"Lỗi không xác định trong Markowitz: {e}")
with tab3:
    st.header("Huấn luyện và đánh giá PPO trong tối ưu hóa danh mục và xây dựng trên chiến lược nền Momemtum")

    if 'df' not in st.session_state:
        st.info("Tải dữ liệu trước")
    else:
        df = st.session_state['df']
        tickers = sorted(df['id'].unique())
        tickers = [t for t in tickers if 'vn30' not in t.lower()]
        n_assets = len(tickers)

        # Inputs
        window_size = st.number_input("Số ngày của cửa sổ quan sát", min_value=3, max_value=252, value=20)
        timesteps = st.number_input("Total timesteps (PPO)", min_value=1000, max_value=5_000_000, value=20000, step=1000)
        eval_interval = st.number_input("Thực hiện đánh giá sau mỗi số bước huấn luyện nhất định", min_value=1000, max_value=200000, value=5000, step=1000)
        blend_alpha = st.slider("Blend Markowitz vs PPO (alpha = weight on Markowitz)", 0.0, 1.0, 0.5)
        momentum_lookback = st.number_input("Khoảng thời gian tính động lượng (tính theo ngày)", min_value=2, max_value=252, value=20)
        momentum_topk = st.number_input("Top K cổ phiếu có động lượng cao nhất", min_value=1, max_value=max(1, n_assets), value=min(5, max(1, n_assets)))

        train_btn = st.button("Huấn luyện PPO")
        eval_btn = st.button("Đánh giá PPO")
        import numpy as np
        import pandas as pd
        import matplotlib.pyplot as plt
        from scipy.optimize import minimize as _minimize
        def _softmax(x):
            a = np.asarray(x, dtype=float)
            ex = np.exp(a - np.nanmax(a))
            s = ex.sum()
            return ex / s if s != 0 else np.ones_like(ex) / len(ex)
        def _compute_nav_metrics(nav_arr):
            nav = np.asarray(nav_arr, dtype=float)
            if nav.size < 2 or np.all(np.isnan(nav)):
                return {"sharpe": float('nan'), "max_drawdown": float('nan')}
            # drop nan at start
            nav = nav[~np.isnan(nav)]
            rets = np.diff(nav) / (nav[:-1] + 1e-12)
            mean_r = np.nanmean(rets)
            std_r = np.nanstd(rets)
            sharpe = (mean_r / (std_r + 1e-12)) * np.sqrt(252) if std_r > 0 else float('nan')
            peak = np.maximum.accumulate(nav)
            drawdown = (nav - peak) / (peak + 1e-12)
            mdd = float(np.min(drawdown)) if drawdown.size > 0 else float('nan')
            return {"sharpe": sharpe, "max_drawdown": mdd}
        def _simulate_momentum(df_local, lookback=20, topk=5, initial_capital=1_000_000):
            price_dict = {}
            for t in tickers:
                sub = df_local[df_local['id'] == t].sort_values('date')
                price_dict[t] = sub['close'].values
            min_len = min([len(v) for v in price_dict.values()])
            price_df = pd.DataFrame({t: price_dict[t][-min_len:] for t in tickers})
            mom = price_df.pct_change(periods=lookback)
            nav = [float(initial_capital)]
            for i in range(lookback, len(price_df)):
                scores = mom.iloc[i]
                selected = list(scores.sort_values(ascending=False).head(topk).index)
                weights = np.zeros(len(tickers), dtype=float)
                for idx, t in enumerate(tickers):
                    if t in selected:
                        weights[idx] = 1.0 / topk
                daily_ret = (price_df.iloc[i].to_numpy(dtype=float) / price_df.iloc[i - 1].to_numpy(dtype=float) - 1.0)
                port_ret = float(np.dot(weights, daily_ret))
                nav.append(nav[-1] * (1.0 + port_ret))
            return np.array(nav, dtype=float)
        def make_env():
            return VN30TradingEnv(df=df, tickers=tickers, window_size=window_size)
        if train_btn:
            try:
                from stable_baselines3 import PPO as SB3PPO
                from stable_baselines3.common.vec_env import DummyVecEnv as SB3DummyVecEnv
                from stable_baselines3.common.vec_env import VecMonitor as SB3VecMonitor
                from stable_baselines3.common.vec_env import VecNormalize as SB3VecNormalize
                from stable_baselines3.common.callbacks import BaseCallback
            except Exception as e:
                st.error("stable-baselines3 hoặc dependencies chưa được cài. Chạy: pip install 'stable-baselines3[extra]' torch\n\n" + str(e))
            else:
                st.info("Tạo env vectorized bắt đầu huấn luyện (chạy trong tiến trình hiện tại).")
                class TrainingEvalCallback(BaseCallback):
                    def __init__(self, eval_env_factory, eval_interval_steps=5000, verbose=0):
                        super().__init__(verbose)
                        self.eval_env_factory = eval_env_factory
                        self.eval_interval_steps = int(eval_interval_steps)
                        self.collected = []
                    def _on_step(self) -> bool:
                        try:
                            if self.eval_interval_steps > 0 and (self.num_timesteps % self.eval_interval_steps) == 0:
                                env_eval = self.eval_env_factory()
                                obs, info = env_eval.reset()
                                done = False
                                nav = []
                                steps = 0
                                while not done and steps < 2000:
                                    action, _ = self.model.predict(obs, deterministic=True)
                                    obs, reward, terminated, truncated, info = env_eval.step(action)
                                    done = bool(terminated or truncated)
                                    pv = info.get('portfolio_value', None)
                                    if pv is None:
                                        try:
                                            pv = env_eval.get_portfolio_value()
                                        except Exception:
                                            pv = float('nan')
                                    nav.append(pv)
                                    steps += 1
                                if len(nav) > 0:
                                    metrics = _compute_nav_metrics(nav)
                                    self.collected.append({
                                        "timesteps": int(self.num_timesteps),
                                        "nav": np.array(nav, dtype=float),
                                        "sharpe": float(metrics['sharpe']) if not np.isnan(metrics['sharpe']) else None,
                                        "mdd": float(metrics['max_drawdown']) if not np.isnan(metrics['max_drawdown']) else None
                                    })
                        except Exception as ee:
                            if self.verbose:
                                print("Eval callback error:", ee)
                        return True
                try:
                    vec_env = SB3DummyVecEnv([lambda: make_env()])
                    vec_env = SB3VecNormalize(SB3VecMonitor(vec_env), norm_obs=True, norm_reward=False, clip_obs=10.0)
                    cb = TrainingEvalCallback(lambda: make_env(), eval_interval_steps=eval_interval, verbose=0)
                    model = SB3PPO('MlpPolicy', vec_env, verbose=1, n_steps=2048, batch_size=64, n_epochs=10)
                    model.learn(total_timesteps=int(timesteps), callback=cb)
                    os.makedirs('models', exist_ok=True)
                    model.save('models/ppo_vn30')
                    st.success("Huấn luyện hoàn tất. Mô hình đã được lưu vào thư mục models/ppo_vn30")
                    if len(cb.collected) > 0:
                        rows = []
                        for r in cb.collected:
                            rows.append({
                                "timesteps": r["timesteps"],
                                "sharpe": r["sharpe"],
                                "max_drawdown": r["mdd"],
                                "final_nav": float(r["nav"][-1]) if r["nav"].size>0 else None
                            })
                        df_metrics = pd.DataFrame(rows).sort_values('timesteps')
                        st.subheader("Các chỉ số được thu thập trong quá trình huấn luyện")
                        st.dataframe(df_metrics, use_container_width=True)
                        last = cb.collected[-1]
                        fig, ax = plt.subplots(figsize=(10,4))
                        ax.plot(last['nav'])
                        ax.set_title(f"Giá trị tài sản ròng (NAV) trong lần đánh giá gần nhất (tại {last['timesteps']} bước huấn luyện)")
                        ax.set_xlabel("Step")
                        ax.set_ylabel("NAV")
                        st.pyplot(fig)
                    else:
                        st.info("Không có chỉ số đánh giá nào được thu thập trong quá trình huấn luyện.")
                except Exception as e:
                    st.error("Quá trình huấn luyện bị lỗi: " + str(e))

        # ---------------- QUICK EVAL ----------------
        if eval_btn:
            model_path = 'models/ppo_vn30'
            if not (os.path.exists(model_path) or os.path.exists(model_path + '.zip')):
                st.warning("Không tìm thấy mô hình. Hãy huấn luyện trước hoặc đặt mô hình vào thư mục models/ppo_vn30")
            else:
                try:
                    from stable_baselines3 import PPO as SB3PPO
                except Exception as e:
                    st.error("Thư viện stable-baselines3 chưa được cài đặt: " + str(e))
                else:
                    try:
                        env_eval = make_env()
                        obs, info = env_eval.reset()
                        model = SB3PPO.load('models/ppo_vn30')
                        navs = []
                        weight_hist = []
                        terminated = False
                        step = 0
                        max_steps_eval = 2000
                        while not terminated and step < max_steps_eval:
                            action, _ = model.predict(obs, deterministic=True)
                            try:
                                a = np.asarray(action, dtype=float)
                                if a.ndim == 1 and a.size == n_assets:
                                    w = _softmax(a)
                                elif a.size >= n_assets:
                                    w = _softmax(a.ravel()[:n_assets])
                                else:
                                    flat = a.ravel()
                                    s = float(flat[0]) if flat.size>0 else 0.0
                                    try:
                                        mean = calculate_annualized_returns(df)
                                        cov = calculate_cov_matrix(df)
                                        mean = mean.reindex(tickers).dropna()
                                        cov = cov.loc[mean.index, mean.index]
                                        if len(mean) >= 2:
                                            def obj_minvar(x):
                                                return float(x @ cov.values @ x)
                                            init = np.ones(len(mean))/len(mean)
                                            cons = ({'type':'eq','fun':lambda x: x.sum()-1.0},)
                                            bnds = tuple((0.0,1.0) for _ in range(len(mean)))
                                            res = _minimize(obj_minvar, init, bounds=bnds, constraints=cons)
                                            mv = res.x if res.success else init
                                            mw_full = np.zeros(n_assets, dtype=float)
                                            for i,t in enumerate(mean.index):
                                                mw_full[tickers.index(t)] = mv[i]
                                        else:
                                            mw_full = np.ones(n_assets, dtype=float) / n_assets
                                    except Exception:
                                        mw_full = np.ones(n_assets, dtype=float) / n_assets
                                    s2 = (np.tanh(s) + 1.0) / 2.0
                                    w = s2 * mw_full
                                    if w.sum() == 0:
                                        w = np.ones_like(w) / len(w)
                                    else:
                                        w = w / w.sum()
                            except Exception:
                                w = np.ones(n_assets, dtype=float) / max(1, n_assets)

                            obs, reward, terminated, truncated, info = env_eval.step(action)
                            pv = info.get('portfolio_value', None)
                            if pv is None:
                                try:
                                    pv = env_eval.get_portfolio_value()
                                except Exception:
                                    pv = float('nan')
                            navs.append(pv if pv is not None else float('nan'))
                            weight_hist.append(np.array(w, dtype=float))
                            step += 1

                        if len(navs) == 0:
                            st.warning("Không có bước nào được thực hiện trong quá trình đánh giá.")
                        else:
                            nav_arr = np.array(navs, dtype=float)
                            fig, ax = plt.subplots(figsize=(10,4))
                            ax.plot(nav_arr)
                            ax.set_title("“Giá trị tài sản ròng (NAV) trong lần đánh giá")
                            ax.set_xlabel("Step")
                            ax.set_ylabel("NAV")
                            st.pyplot(fig)

                            metrics = _compute_nav_metrics(nav_arr)
                            st.metric("Sharpe", f"{metrics['sharpe']:.3f}" if metrics['sharpe'] is not None and not np.isnan(metrics['sharpe']) else "N/A")
                            st.metric("Max Drawdown", f"{metrics['max_drawdown']:.2%}" if metrics['max_drawdown'] is not None and not np.isnan(metrics['max_drawdown']) else "N/A")
                            st.metric("Final NAV", f"{nav_arr[-1]:,.2f}")
                            wh = np.vstack(weight_hist[-min(20, len(weight_hist)):]) if len(weight_hist) > 0 else np.zeros((0, n_assets))
                            if wh.size > 0:
                                df_wh = pd.DataFrame(wh, columns=tickers)
                                st.subheader("Phân bổ danh mục trong các bước đánh giá gần đây")
                                try:
                                    import seaborn as sns
                                    fig, ax = plt.subplots(figsize=(12, 6))
                                    sns.heatmap(df_wh.T, cmap="coolwarm", cbar=True, ax=ax,
                                                xticklabels=[f"Step-{i}" for i in range(len(df_wh))],
                                                yticklabels=tickers)
                                    ax.set_title("Heatmap of Recent Portfolio Weights)")
                                    ax.set_xlabel("Giai đoạn đánh giá")
                                    ax.set_ylabel("Mã cổ phiếu ")
                                    st.pyplot(fig)
                                except Exception as e:
                                    st.warning(f"Không thể hiển thị bản đồ nhiệt: {e}")
                                    st.dataframe(df_wh, use_container_width=True)
                                try:
                                    mean = calculate_annualized_returns(df)
                                    cov = calculate_cov_matrix(df)
                                    mean = mean.reindex(tickers).dropna()
                                    cov = cov.loc[mean.index, mean.index]
                                    if len(mean) >= 2:
                                        if callable(globals().get('optimize_markowitz')):
                                            w_series, _, _, _ = optimize_markowitz(mean, cov, method='variance', lambda_l2=0.0, max_weight=1.0)
                                            mw = w_series.reindex(tickers).fillna(0).astype(float).values
                                        else:
                                            def obj_mv(x):
                                                return float(x @ cov.values @ x)
                                            init = np.ones(len(mean)) / len(mean)
                                            cons = ({'type': 'eq', 'fun': lambda x: x.sum() - 1.0},)
                                            bnds = tuple((0.0, 1.0) for _ in range(len(mean)))
                                            res = minimize(obj_mv, init, bounds=bnds, constraints=cons)
                                            mv = res.x if res.success else init
                                            mw = np.zeros(n_assets, dtype=float)
                                            for i, t in enumerate(mean.index):
                                                mw[tickers.index(t)] = mv[i]
                                    else:
                                        mw = np.ones(n_assets, dtype=float) / n_assets
                                except Exception:
                                    mw = np.ones(n_assets, dtype=float) / n_assets
                                avg_ppo_series = df_wh.mean() if isinstance(df_wh, pd.DataFrame) else pd.Series(np.ones(n_assets) / n_assets, index=tickers)
                                avg_ppo = avg_ppo_series.reindex(tickers).fillna(0).astype(float).values
                                mw = np.asarray(mw, dtype=float)
                                blended = float(blend_alpha) * np.asarray(mw, dtype=float) + (1.0 - float(blend_alpha)) * np.asarray(avg_ppo, dtype=float)
                                blended = blended / blended.sum() if blended.sum() > 0 else np.ones_like(blended) / len(blended)
                                df_suggestion = pd.DataFrame({
                                    "Ticker": tickers,
                                    "Markowitz_w": mw,
                                    "Avg_PPO_w": avg_ppo,
                                    "Blended_w": blended
                                }).sort_values('Blended_w', ascending=False)
                                st.subheader("Lựa chọn thông minh (Markowitz + PPO Blend)")
                                fig2, ax2 = plt.subplots(figsize=(12, 6))
                                bar_width = 0.25
                                x = np.arange(len(df_suggestion))
                                ax2.bar(x - bar_width, df_suggestion['Markowitz_w'], width=bar_width, label='Markowitz', alpha=0.7)
                                ax2.bar(x, df_suggestion['Avg_PPO_w'], width=bar_width, label='Avg PPO', alpha=0.7)
                                ax2.bar(x + bar_width, df_suggestion['Blended_w'], width=bar_width, label='Blended', alpha=0.8)
                                ax2.set_xticks(x)
                                ax2.set_xticklabels(df_suggestion['Ticker'], rotation=45)
                                ax2.set_ylabel("Weight")
                                ax2.set_title("So sánh tỷ trọng danh mục: Markowitz so với PPO và mô hình pha trộn (Blended")
                                ax2.legend()
                                st.pyplot(fig2)
                                st.dataframe(df_suggestion, use_container_width=True)
                                csv_buf = df_suggestion.to_csv(index=False).encode('utf-8')
                                st.download_button("Tải xuống danh mục đầu tư được đề xuất (CSV)", csv_buf, file_name="portfolio.csv")
                            else:
                                st.info("Không có dữ liệu lịch sử tỷ trọng để tính danh mục pha trộn.")
                    except Exception as e:
                        st.error("Evaluation failed: " + str(e))
st.sidebar.markdown("""
### <i class="bi bi-lightning-charge-fill icon"></i> Hướng dẫn nhanh

<i class="bi bi-hand-thumbs-up-fill icon"></i> **Chào mừng bạn đến Trợ lý đầu tư thông minh**  
Đây là nơi bạn có thể:
<i class="bi bi-folder2-open icon"></i> **Tải dữ liệu VN30** trong tab *Dữ liệu*  
<i class="bi bi-graph-up-arrow icon"></i> **Chạy Danh mục Markowitz tối ưu** để chọn danh mục tối ưu  
<i class="bi bi-robot icon"></i> **Huấn luyện & đánh giá PPO Agent** trong tab *Training PPO*  

💡 *Nếu chưa có file, bạn có thể dùng dữ liệu mẫu.*
""", unsafe_allow_html=True)