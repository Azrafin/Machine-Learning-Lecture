import time
import numpy as np
import pygame
import matplotlib.pyplot as plt


# ==========================================
# 1. ENVIRONMENT (Grid World 6x6)
# ==========================================
class GridWorldEnv:
    def __init__(self):
        self.rows = 6
        self.cols = 6
        self.start = (0, 0)
        self.goal = (5, 5)
        self.walls = {(1, 1), (2, 4), (3, 1), (4, 3), (5,0)}
        self.holes = {(2, 3),(4,1), (3, 3), (0, 4),(1,4), }
        self.actions = {
            0: (-1, 0),  # Atas
            1: (1, 0),   # Bawah
            2: (0, -1),  # Kiri
            3: (0, 1),   # Kanan
        }
        self.state = self.start
        self.max_steps = 50
        self.steps = 0

    def reset(self):
        self.state = self.start
        self.steps = 0
        return self._state_to_idx(self.state)

    def _state_to_idx(self, pos):
        return pos[0] * self.cols + pos[1]

    def _idx_to_state(self, idx):
        return (idx // self.cols, idx % self.cols)

    def step(self, action):
        self.steps += 1
        r, c = self.state
        dr, dc = self.actions[action]
        nr, nc = r + dr, c + dc

        if not (0 <= nr < self.rows and 0 <= nc < self.cols) or (nr, nc) in self.walls:
            reward = -10
            done = False
            next_state = self.state
        else:
            next_state = (nr, nc)
            if next_state == self.goal:
                reward = 100
                done = True
            elif next_state in self.holes:
                reward = -100
                done = True
            else:
                reward = -1
                done = False

        if self.steps >= self.max_steps and not done:
            done = True

        self.state = next_state
        return self._state_to_idx(self.state), reward, done


# ==========================================
# 2. AGENT (Tabular Q-Learning)
# ==========================================
class QLearningAgent:
    def __init__(
        self,
        n_states,
        n_actions,
        lr=0.1,
        gamma=0.95,
        epsilon=1.0,
        eps_decay=0.99,
        eps_min=0.05,
    ):
        self.q_table = np.zeros((n_states, n_actions))
        self.lr = lr
        self.gamma = gamma
        self.epsilon = epsilon
        self.eps_decay = eps_decay
        self.eps_min = eps_min
        self.n_actions = n_actions

    def choose_action(self, state, greedy=False):
        if not greedy and np.random.rand() < self.epsilon:
            return np.random.randint(self.n_actions)
        q_vals = self.q_table[state]
        max_q = np.max(q_vals)
        best_actions = np.where(q_vals == max_q)[0]
        return np.random.choice(best_actions)

    def learn(self, state, action, reward, next_state, done):
        target = reward if done else reward + self.gamma * np.max(self.q_table[next_state])
        td_error = target - self.q_table[state, action]
        self.q_table[state, action] += self.lr * td_error

    def decay_epsilon(self):
        self.epsilon = max(self.eps_min, self.epsilon * self.eps_decay)


# ==========================================
# 3. TRAINING, EVALUASI, & GRAFIK
# ==========================================
def train_agent(env, agent, episodes=500):
    rewards_history = []
    steps_history = []

    for _ in range(episodes):
        state = env.reset()
        total_reward = 0
        done = False

        while not done:
            action = agent.choose_action(state, greedy=False)
            next_state, reward, done = env.step(action)
            agent.learn(state, action, reward, next_state, done)
            state = next_state
            total_reward += reward

        agent.decay_epsilon()
        rewards_history.append(total_reward)
        steps_history.append(env.steps)

    return rewards_history, steps_history


def evaluate_agent(env, agent, episodes=20):
    success = 0
    total_rewards = []
    total_steps = []

    for _ in range(episodes):
        state = env.reset()
        ep_reward = 0
        done = False

        while not done:
            action = agent.choose_action(state, greedy=True)
            state, reward, done = env.step(action)
            ep_reward += reward

        if env.state == env.goal:
            success += 1
        total_rewards.append(ep_reward)
        total_steps.append(env.steps)

    print("=== HASIL EVALUASI AGENT (GREEDY POLICY) ===")
    print(f"Jumlah Episode Uji : {episodes}")
    print(f"Success Rate       : {(success / episodes) * 100:.1f}%")
    print(f"Rata-rata Reward   : {np.mean(total_rewards):.2f}")
    print(f"Rata-rata Langkah  : {np.mean(total_steps):.2f}")


def plot_training_curve(rewards, steps):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    window = 20
    moving_avg_r = np.convolve(rewards, np.ones(window) / window, mode="valid")
    axes[0].plot(rewards, alpha=0.3, label="Total Reward / Episode")
    axes[0].plot(
        range(window - 1, len(rewards)),
        moving_avg_r,
        color="tab:blue",
        label=f"Moving Avg ({window})",
    )
    axes[0].set_title("Kurva Pembelajaran: Total Reward")
    axes[0].set_xlabel("Episode")
    axes[0].set_ylabel("Reward")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(steps, color="tab:orange", alpha=0.7)
    axes[1].set_title("Jumlah Langkah per Episode")
    axes[1].set_xlabel("Episode")
    axes[1].set_ylabel("Langkah")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("training_curve.png", dpi=150)
    print("Grafik training disimpan ke training_curve.png")
    plt.close()


# ==========================================
# 4. VISUALISASI PYGAME
# ==========================================
def run_pygame_demo(env, agent):
    pygame.init()
    cell_size = 90
    width = env.cols * cell_size
    height = env.rows * cell_size + 60
    screen = pygame.display.set_mode((width, height))
    pygame.display.set_caption("Praktikum RL: Q-Learning Grid World")

    font_val = pygame.font.SysFont("consolas", 14)
    font_ui = pygame.font.SysFont("consolas", 18, bold=True)
    clock = pygame.time.Clock()

    bg_color = (245, 247, 250)
    grid_line = (200, 205, 215)
    wall_color = (55, 65, 81)
    hole_color = (220, 38, 38)
    goal_color = (22, 163, 74)
    start_color = (219, 234, 254)
    agent_color = (37, 99, 235)
    text_dark = (30, 41, 59)

    def draw_arrow(cx, cy, action):
        size = 16
        if action == 0:
            pts = [(cx, cy - size), (cx - 7, cy - 3), (cx + 7, cy - 3)]
        elif action == 1:
            pts = [(cx, cy + size), (cx - 7, cy + 3), (cx + 7, cy + 3)]
        elif action == 2:
            pts = [(cx - size, cy), (cx - 3, cy - 7), (cx - 3, cy + 7)]
        else:
            pts = [(cx + size, cy), (cx + 3, cy - 7), (cx + 3, cy + 7)]
        pygame.draw.polygon(screen, (100, 116, 139), pts)

    state = env.reset()
    ep_reward = 0
    done = False
    running = True
    step_delay = 0.35
    last_step_time = time.time()

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_r:
                state = env.reset()
                ep_reward = 0
                done = False

        if not done and (time.time() - last_step_time) >= step_delay:
            action = agent.choose_action(state, greedy=True)
            state, reward, done = env.step(action)
            ep_reward += reward
            last_step_time = time.time()

        screen.fill(bg_color)

        for r in range(env.rows):
            for c in range(env.cols):
                rect = pygame.Rect(c * cell_size, r * cell_size, cell_size, cell_size)
                pos = (r, c)

                if pos in env.walls:
                    pygame.draw.rect(screen, wall_color, rect)
                elif pos in env.holes:
                    pygame.draw.rect(screen, hole_color, rect)
                    lbl = font_val.render("HOLE", True, (255, 255, 255))
                    screen.blit(lbl, lbl.get_rect(center=rect.center))
                elif pos == env.goal:
                    pygame.draw.rect(screen, goal_color, rect)
                    lbl = font_val.render("GOAL", True, (255, 255, 255))
                    screen.blit(lbl, lbl.get_rect(center=rect.center))
                else:
                    if pos == env.start:
                        pygame.draw.rect(screen, start_color, rect)
                    idx = env._state_to_idx(pos)
                    best_a = int(np.argmax(agent.q_table[idx]))
                    v_val = float(np.max(agent.q_table[idx]))

                    draw_arrow(rect.centerx, rect.centery - 6, best_a)
                    val_txt = font_val.render(f"V={v_val:.1f}", True, text_dark)
                    screen.blit(
                        val_txt,
                        val_txt.get_rect(center=(rect.centerx, rect.bottom - 16)),
                    )

                pygame.draw.rect(screen, grid_line, rect, 2)

        ar, ac = env.state
        agent_center = (
            ac * cell_size + cell_size // 2,
            ar * cell_size + cell_size // 2,
        )
        pygame.draw.circle(screen, agent_color, agent_center, cell_size // 4)
        pygame.draw.circle(screen, (255, 255, 255), agent_center, cell_size // 4, 2)

        status_text = f"Steps: {env.steps} | Reward: {ep_reward} | [R] Restart Demo"
        if done and env.state == env.goal:
            status_text = f"GOAL! Steps: {env.steps} | Reward: {ep_reward} | [R] Ulang"
        ui_surface = font_ui.render(status_text, True, text_dark)
        screen.blit(ui_surface, (16, height - 40))

        pygame.display.flip()
        clock.tick(60)

    pygame.quit()


# ==========================================
# 5. ENTRY POINT
# ==========================================
if __name__ == "__main__":
    np.random.seed(42)
    env = GridWorldEnv()
    agent = QLearningAgent(
        n_states=env.rows * env.cols,
        n_actions=len(env.actions),
        lr=0.1,
        gamma=0.95,
        epsilon=1.0,
        eps_decay=0.99,
        eps_min=0.05,
    )

    print("Memulai training Q-Learning (500 episode)...")
    rewards, steps = train_agent(env, agent, episodes=500)
    plot_training_curve(rewards, steps)
    evaluate_agent(env, agent, episodes=20)
    run_pygame_demo(env, agent)