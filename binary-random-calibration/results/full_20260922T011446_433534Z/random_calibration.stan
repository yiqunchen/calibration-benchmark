data {
  int<lower=2> K;
  array[K] int<lower=0> V;
  array[K, K] int<lower=0> C;
  vector<lower=0>[K] alpha_p;
  array[K] vector<lower=0>[K] eta_M;
}
transformed data {
  array[K] int<lower=0> n;
  for (i in 1:K) {
    n[i] = sum(C[i]);
  }
}
parameters {
  simplex[K] p;
  array[K] simplex[K] M;
}
transformed parameters {
  simplex[K] q;
  q = rep_vector(0.0, K);
  for (i in 1:K) {
    q += p[i] * M[i];
  }
}
model {
  p ~ dirichlet(alpha_p);
  for (i in 1:K) {
    M[i] ~ dirichlet(eta_M[i]);
    C[i] ~ multinomial(M[i]);
  }
  n ~ multinomial(p);
  V ~ multinomial(q);
}
