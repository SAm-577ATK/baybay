import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt
from scipy.optimize import minimize

class OrnsteinUhlenbeck:
  def __init__(self, mu, kappa, sigma, dt):
    self.mu = np.array(mu)
    self.kappa = np.array(kappa)
    self.sigma = np.array(sigma)

    self.dt = dt
    self.phi = np.exp(-self.kappa * dt)

  def forward(self, particles, regimes):
    noise = np.random.randn(len(particles))
    return self.mu[regimes] + self.phi[regimes] * (particles - self.mu[regimes]) + self.sigma[regimes] * np.sqrt(self.dt) * noise

class RegimeSwitchingParticleFilter:
  def __init__(self, model, P, N, obs_sigma):
    self.model = model
    self.P = P
    self.N = N
    self.obs_sigma = obs_sigma

  def systematic_resample(self, weights):
    N = len(weights)

    positions = (np.arange(N) + np.random.uniform()) / N
    indexes = np.zeros(N, dtype=int)
    cumulative_sum = np.cumsum(weights)

    i, j = 0, 0
    while i < N:
      if positions[i] < cumulative_sum[j]:
        indexes[i] = j
        i += 1
          
      else:
        j += 1

    return indexes

  def filter_train(self, observations):
    T = len(observations)
    particles = np.full(self.N, observations[0])
    regimes = np.random.choice([0, 1], size=self.N)
    weights = np.ones(self.N) / self.N
    filtered = np.zeros(T)

    for t in range(T):
      if t > 0:
        u = np.random.rand(self.N)
        new_regimes = regimes.copy()

        mask0, mask1 = regimes == 0, regimes == 1

        new_regimes[mask0] = np.where(u[mask0] < self.P[0, 0], 0, 1)
        new_regimes[mask1] = np.where(u[mask1] < self.P[1, 1], 1, 0)
        regimes = new_regimes

        particles = self.model.forward(particles, regimes)

      diff = observations[t] - particles

      log_likelihood = -0.5 * (diff**2) / (self.obs_sigma**2)
      log_likelihood -= np.max(log_likelihood)
      likelihood = np.exp(log_likelihood)

      weights *= likelihood
      weights += 1e-300
      weights /= np.sum(weights)

      filtered[t] = np.sum(weights * particles)
      indexes = self.systematic_resample(weights)
      particles = particles[indexes]

      regimes = regimes[indexes]
      weights.fill(1.0 / self.N)

    return filtered, particles, regimes

  def predict(self, particles, regimes, steps):
    predictions = np.zeros(steps)
    for t in range(steps):
      u = np.random.rand(self.N)
      new_regimes = regimes.copy()
      mask0, mask1 = regimes == 0, regimes == 1

      new_regimes[mask0] = np.where(u[mask0] < self.P[0, 0], 0, 1)
      new_regimes[mask1] = np.where(u[mask1] < self.P[1, 1], 1, 0)
      regimes = new_regimes

      particles = self.model.forward(particles, regimes)
      predictions[t] = np.mean(particles)

    return predictions

  def particle_loglikelihood(self, observations):
    T = len(observations)

    particles = np.full(self.N, observations[0])
    regimes = np.random.choice([0, 1], size=self.N)
    weights = np.ones(self.N) / self.N

    logl = 0.0
    for t in range(T):
      if t > 0:
        u = np.random.rand(self.N)
        new_regimes = regimes.copy()
        mask0, mask1 = regimes == 0, regimes == 1

        new_regimes[mask0] = np.where(u[mask0] < self.P[0, 0], 0, 1)
        new_regimes[mask1] = np.where(u[mask1] < self.P[1, 1], 1, 0)
        regimes = new_regimes

        particles = self.model.forward(particles, regimes)

      diff = observations[t] - particles
      log_likelihood = -0.5 * (diff**2) / (self.obs_sigma**2)
      log_likelihood -= np.max(log_likelihood)
      likelihood = np.exp(log_likelihood)

      weights *= likelihood
      weights += 1e-300
      weights /= np.sum(weights)

      logl += np.log(np.sum(weights) + 1e-300)

      indexes = self.systematic_resample(weights)
      particles = particles[indexes]
      regimes = regimes[indexes]

      weights.fill(1.0 / self.N)

    return logl

ticker = "^VIX"
period_time = '1y'
measurement_frequency = '4h'
data = yf.download(ticker, period=period_time, interval=measurement_frequency, progress=False)
iv = data["Close"].dropna() / 100
dates = iv.index
iv = iv.values

split_ratio = 0.7
split_index = int(len(iv) * split_ratio)

iv_train = iv[:split_index]
iv_test = iv[split_index:]
dates_train = dates[:split_index]
dates_test = dates[split_index:]

def negative_loglikelihood(params, observations, dt, P, N, obs_sigma):
  mu = [params[0], params[1]]
  kappa = [params[2], params[3]]
  sigma = [params[4], params[5]]

  model = OrnsteinUhlenbeck(mu, kappa, sigma, dt)
  pf = RegimeSwitchingParticleFilter(model, P, N, obs_sigma)
  
  return -pf.particle_loglikelihood(observations)

dt = 1/252
N = 8000
obs_sigma = 0.02
P = np.array([[0.98, 0.02], [0.05, 0.95]])
guess_params = [0.18, 0.30, 5.0, 1.5, 0.05, 0.20]

result = minimize(negative_loglikelihood, guess_params, args=(iv_train, dt, P, N, obs_sigma), method="Nelder-Mead", options={"maxiter":500})

mu_hat = [result.x[0], result.x[1]]
kappa_hat = [result.x[2], result.x[3]]
sigma_hat = [result.x[4], result.x[5]]

model_hat = OrnsteinUhlenbeck(mu_hat, kappa_hat, sigma_hat, dt)
pf_hat = RegimeSwitchingParticleFilter(model_hat, P, N, obs_sigma)

filtered_train, particles_final, regimes_final = pf_hat.filter_train(iv_train)
predicted_test = pf_hat.predict(particles_final, regimes_final, len(iv_test))

plt.figure(figsize=(12,6))
plt.plot(dates_train, iv_train, color="steelblue", alpha=0.6)
plt.plot(dates_test, iv_test, color="orange", alpha=0.8)
plt.plot(dates_train, filtered_train, color="navy", linewidth=2)
plt.plot(dates_test, predicted_test, color="red", linestyle="--", linewidth=2)
plt.axvline(dates[split_index], color="black", linestyle=":")
plt.title("Out-of-Sample Regime-Switching Prediction")
plt.show()