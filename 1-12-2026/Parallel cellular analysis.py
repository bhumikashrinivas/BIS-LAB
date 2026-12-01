import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import convolve2d

class StockMarketPCA:
    def __init__(self, grid_size=100, initial_price=500.0, alpha=0.06, noise_level=0.10):
        """
        grid_size: 100x100 trader grid (10,000 traders)
        initial_price: Starting price of $500
        alpha: Moderate-high sensitivity (0.06)
        noise_level: Low random noise (0.10) -> strong, sustained herding waves
        """
        self.grid_size = grid_size
        self.price = initial_price
        self.alpha = alpha
        self.noise_level = noise_level
       
        # Start with bearish pessimism: 50% Sell, 35% Hold, 15% Buy
        self.grid = np.random.choice([-1, 0, 1], size=(grid_size, grid_size), p=[0.50, 0.35, 0.15])
       
        # Moore neighborhood kernel (sums the 8 surrounding cells)
        self.kernel = np.ones((3, 3), dtype=int)
        self.kernel[1, 1] = 0
       
        self.price_history = [self.price]
        self.sentiment_history = []

    def step(self, external_shock=0.0):
        """
        Updates all cells in parallel for one time step (1 trading day).
        """
        # 1. Parallel Neighbor Evaluation
        neighbor_sentiment = convolve2d(self.grid, self.kernel, mode='same', boundary='wrap')
       
        # 2. Combine local peer pressure with global market news/shock
        total_influence = (neighbor_sentiment / 8.0) + external_shock
       
        # 3. Apply Transition Rules in Parallel (Threshold = 0.20)
        new_grid = np.zeros_like(self.grid)
        new_grid[total_influence > 0.20] = 1    # Bullish consensus -> Buy
        new_grid[total_influence < -0.20] = -1  # Bearish consensus -> Sell
       
        # 4. Inject Randomness
        random_mask = np.random.rand(self.grid_size, self.grid_size) < self.noise_level
        random_actions = np.random.choice([-1, 0, 1], size=(self.grid_size, self.grid_size))
        new_grid[random_mask] = random_actions[random_mask]
       
        self.grid = new_grid
       
        # 5. Update Stock Price based on Net Supply & Demand
        net_demand = np.mean(self.grid)
        self.sentiment_history.append(net_demand)
       
        self.price *= (1 + self.alpha * net_demand)
        self.price_history.append(self.price)

    def run_simulation(self, days=350):
        for day in range(days):
            # Scenario: Early dip -> Massive tech boom -> Sudden bubble burst
            if day == 40:
                shock = -0.30   # Early market scare
            elif day == 120:
                shock = 0.65    # Massive bullish catalyst (starts a huge rally)
            elif day == 270:
                shock = -0.75   # Severe bubble burst / crash
            else:
                shock = 0.0
                
            self.step(external_shock=shock)

    def plot_results(self):
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4))
       
        # Plot 1: Stock Price Trajectory
        ax1.plot(self.price_history, color='darkgreen', linewidth=2.0)
        ax1.set_title("Simulated Stock Price (Boom & Bust)")
        ax1.set_xlabel("Trading Days")
        ax1.set_ylabel("Price ($)")
        ax1.grid(True, alpha=0.3)
       
        # Plot 2: Net Market Sentiment
        ax2.plot(self.sentiment_history, color='darkorange', alpha=0.8)
        ax2.axhline(0, color='black', linestyle='--', linewidth=0.8)
        ax2.set_title("Net Market Sentiment (Buy vs. Sell)")
        ax2.set_xlabel("Trading Days")
        ax2.set_ylabel("Net Demand")
        ax2.grid(True, alpha=0.3)
       
        # Plot 3: Final Trader Grid State
        cmap = plt.get_cmap('coolwarm_r', 3)
        im = ax3.imshow(self.grid, cmap=cmap, vmin=-1, vmax=1)
        ax3.set_title("Final Trader Grid (Blue=Buy, Red=Sell)")
        plt.colorbar(im, ax=ax3, ticks=[-1, 0, 1])
       
        plt.tight_layout()
        plt.show()

# --- Execution ---
if __name__ == "__main__":
    np.random.seed(777)  # Different seed for a fresh simulation
    market = StockMarketPCA(grid_size=100, initial_price=500.0, alpha=0.06, noise_level=0.10)
    market.run_simulation(days=350)
    market.plot_results()
