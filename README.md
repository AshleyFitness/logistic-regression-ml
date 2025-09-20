# Logistic Regression from Scratch

**Author:** Antoine Koltou

---

## Presentation

This is a simple and easy-to-grasp implementation of logistic regression written in Python.  
If you're more interested in the coding aspect, feel free to explore the source code — it's short and straightforward.  
However, if you're here for the mathematical side of things, this document summarizes everything you need to know.

---

## The Model

Logistic regression is a linear classifier that uses the sigmoid function to model probabilities:

$$
\sigma(z) = \frac{1}{1 + e^{-z}}, \quad z \in \mathbb{R}, \quad \sigma(z) \in [0,1]
$$

The key advantage of the sigmoid function is that it maps any real-valued input \(z\) into the interval \([0,1]\), ensuring that our predictions stay within the valid range of probabilities.

Given a feature vector

$$
x \in \mathbb{R}^n
$$

and a parameter vector

$$
\theta \in \mathbb{R}^n,
$$


the prediction is computed as:

$$
\hat{y} = \sigma(x \cdot \theta) \in [0,1]
$$

In our case, the goal is to predict whether a Titanic passenger survived or not, based on a selection of personal features.

---

## Dataset

Let:

$$
X \in \mathbb{R}^{m \times n}
$$

be the matrix of input features, with \( m \) samples (rows) and \( n \) features (columns).

And

$$
y \in \mathbb{R}^{m}
$$

be the label vector, where each

$$
y_i \in \{0, 1\}
$$
$$
X =
\begin{bmatrix}
\rightarrow & x_1 & \rightarrow \\
\rightarrow & x_2 & \rightarrow \\
\vdots & \vdots & \vdots \\
\rightarrow & x_m & \rightarrow
\end{bmatrix}, \quad
y =
\begin{bmatrix}
y_1 \\
y_2 \\
\vdots \\
y_m
\end{bmatrix}
$$

---

## Cost Function

In Logistic Regression, our goal is to maximize the likelihood function, to make our predictions as close as possible to the true target values. The likelihood looks like this:

$$
\mathcal{L}(\theta) = 
\prod_{i: y_i = 1} p(x_i) \cdot 
\prod_{i: y_i = 0} (1 - p(x_i))
$$

This formula is one of my favorites, because you can immediately see that errors are way more impactful on the likelihood than correct answers. A single badly predicted sample can completely destroy the product.

However, there's another way to write the likelihood function, which is more compact and widely used:

$$
\mathcal{L}(\theta) = 
\prod_{i=1}^{m} 
\left[ \sigma(x_i \cdot \theta)^{y_i} 
\cdot 
(1 - \sigma(x_i \cdot \theta))^{(1 - y_i)} \right]
$$

Where the sigmoid function is defined as:

$$
\sigma(z) = \frac{1}{1 + e^{-z}}
$$

Using this classic likelihood form is quite a pain. Differentiating it is not straightforward, and symbolic manipulations become messy. So we log it, to make the math easier and the gradient much more readable (see: log-likelihood).

$$
\log \mathcal{L}(\theta) = 
\sum_{i=1}^{m} 
\left[
y_i \cdot \log(\sigma(x_i \cdot \theta)) + 
(1 - y_i) \cdot \log(1 - \sigma(x_i \cdot \theta))
\right]
$$

As you can see, we went from a product to a sum — that's thanks to those sweet log properties we all learned back in high school.

However, as I mentioned before, the likelihood must be *maximized*, but gradient descent is a *minimization algorithm* (we're going downhill, not uphill). So to make it work, we simply negate the function, transforming it into a cost function.

We also divide by \( m \), the number of training examples, for normalization.

So here is the final form of the cost function:

$$
J(\theta) = -\frac{1}{m} \sum_{i=1}^{m}
\left[
y_i \cdot \log(\sigma(x_i \cdot \theta)) + 
(1 - y_i) \cdot \log(1 - \sigma(x_i \cdot \theta))
\right]
$$

---

## Optimization: Gradient Descent

To minimize $J(\theta)$, we compute the gradient of the cost function with respect to $\theta$.

### Chain Rule Decomposition

We break down

$$
J(\theta) = f(\theta) + g(\theta),
$$

with:

$$
f(\theta) = y_i \cdot \log(\sigma(x_i \cdot \theta))
$$

and

$$
g(\theta) = (1 - y_i) \cdot \log(1 - \sigma(x_i \cdot \theta)).
$$

---

### Gradient of $f(\theta)$

Let:

$$
u = y_i, \quad \frac{du}{d\theta} = 0,
$$

$$
v = \log(\sigma(x_i \cdot \theta)), \quad \frac{dv}{d\theta} = \frac{1}{\sigma(z)} \cdot \sigma(z)(1 - \sigma(z)) \cdot x_i = (1 - \sigma(x_i \cdot \theta)) x_i.
$$

Then:

$$
\frac{d}{d\theta} f(\theta) = y_i (1 - \sigma(x_i \cdot \theta)) x_i.
$$

---

### Gradient of $g(\theta)$

Let:

$$
u = (1 - y_i), \quad \frac{du}{d\theta} = 0,
$$

$$
v = \log(1 - \sigma(x_i \cdot \theta)), \quad \frac{dv}{d\theta} = \frac{-1}{1 - \sigma(z)} \cdot \sigma(z)(1 - \sigma(z)) \cdot x_i = -\sigma(x_i \cdot \theta) x_i.
$$

Then:

$$
\frac{d}{d\theta} g(\theta) = -(1 - y_i) \sigma(x_i \cdot \theta) x_i.
$$

---

### Final Gradient Expression

Combining both terms:

$$
\nabla_\theta J = -\frac{1}{m} \sum_{i=1}^{m} \left[ y_i (1 - \sigma(x_i \cdot \theta)) x_i - (1 - y_i) \sigma(x_i \cdot \theta) x_i \right].
$$

---

### Gradient Descent Update Rule

Finally, the gradient descent update rule is:

$$
\theta := \theta - \alpha \cdot \nabla_\theta J,
$$

where:

- $\alpha$ is the learning rate,
- $\nabla_\theta J$ is the gradient of the cost function.

You can repeat this as many times as you please.

---

## Additional Note

The code has been completely written by me and that's also the case for the math calculations. However, since I struggle a lot with grammar (no matter the language), probably because of some sort of dyslexia, I've made the corrections by AI. Thanks to AI, I've managed to convert my text directly into a LaTeX document.

---
