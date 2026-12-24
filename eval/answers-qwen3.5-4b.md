# Eval answers from qwen3.5:4b

## 1. What does the squeeze theorem say?

The Squeeze Theorem states that if a function $g(x)$ is "squeezed" between two other functions $f(x)$ and $h(x)$ such that $f(x) \le g(x) \le h(x)$ near a point $a$, and if the limits of $f(x)$ and $h(x)$ as $x$ approaches $a$ are both equal to the same real number $L$, then the limit of $g(x)$ as $x$ approaches $a$ is also $L$.

This theorem allows us to find the limit of a function by finding the limits of two simpler functions that bound it, provided those bounding functions have known common limits at the point in question [p. 179].

## 2. What does the Intermediate Value Theorem say?

The Intermediate Value Theorem states that if a function $f$ is continuous over a closed, bounded interval $[a, b]$, then for any real number $z$ between $f(a)$ and $f(b)$, there exists a number $c$ in $[a, b]$ such that $f(c) = z$. This means the function must take on every value between its values at the endpoints of the interval. [p. 196]

## 3. What is the quotient rule for derivatives?

The quotient rule states that if $j(x) = \frac{f(x)}{g(x)}$, then its derivative is given by:
$$j'(x) = \frac{f'(x)g(x) - g'(x)f(x)}{(g(x))^2}$$ [p. 263]

This means you take the derivative of the numerator times the denominator, subtract the derivative of the denominator times the numerator, and divide by the square of the denominator.

## 4. What three conditions make a function continuous at a point?

A function $f(x)$ is continuous at a point $a$ if and only if it satisfies the following three conditions:
1. $f(a)$ is defined [p. 188].
2. $\lim_{x \to a} f(x)$ exists [p. 188].
3. $\lim_{x \to a} f(x) = f(a)$ [p. 188].

These conditions ensure that the function has no breaks at point $a$, meaning its graph can be traced without lifting a pencil from the page [p. 187].

## 5. What are the derivatives of sin x and cos x?

The derivative of $\sin x$ is $\cos x$, and the derivative of $\cos x$ is $-\sin x$.

This result comes from applying the limit definition of the derivative to trigonometric functions, using specific limit formulas like $\lim_{h \to 0} \frac{\sin h}{h} = 1$ [p. 286]. The proofs show that differentiating $\sin x$ yields $\cos x$, and differentiating $\cos x$ yields $-\sin x$ [p. 286]. These formulas are summarized in Theorem 3.8, which states that the derivative of the sine function is the cosine and the derivative of the cosine function is the negative sine [p. 286].

## 6. What is the epsilon-delta definition of a limit?

The epsilon-delta definition states that $\lim_{x \to a} f(x) = L$ if, for every $\varepsilon > 0$, there exists a $\delta > 0$ such that if $0 < |x - a| < \delta$, then $|f(x) - L| < \varepsilon$. [p. 202]

This definition requires that for any positive distance $\varepsilon$ from the limit $L$, there is a positive distance $\delta$ from $a$ so that values of $x$ closer than $\delta$ to $a$ (excluding $a$ itself) result in function values closer than $\varepsilon$ to $L$. [p. 202]

## 7. How do I differentiate a function that is nested inside another function?

To differentiate a function nested inside another, you use the **chain rule** [p. 295].

The chain rule states that the derivative of a composite function $h(x) = f(g(x))$ is the derivative of the outer function evaluated at the inner function, multiplied by the derivative of the inner function:
$$h'(x) = f'(g(x)) \cdot g'(x)$$ [p. 296]

You apply this by first identifying the outer and inner functions, finding their individual derivatives, and then multiplying them together [p. 296].

## 8. How can I find the slope of a curve when I can't solve its equation for y?

You can find the slope of a curve without solving for $y$ explicitly by using **implicit differentiation** [p. 318].

This technique allows you to find the derivative $\frac{dy}{dx}$ directly from an equation where $y$ is not isolated, such as $x^2 + y^2 = 25$ [p. 317]. Instead of solving for $y$, you differentiate both sides of the equation with respect to $x$, treating $y$ as a function of $x$ and applying the chain rule when differentiating terms containing $y$ [p. 318].

## 9. If a function has a derivative somewhere, can it still have a jump there?

No, if a function has a derivative at a point, it cannot have a jump discontinuity at that point.

The material states that if a function is differentiable at a point, it must be continuous at that point [p. 345]. It also defines a jump discontinuity as occurring when the left-hand limit and right-hand limit both exist but are not equal [p. 216]. For a function to have a derivative, its limit as $x$ approaches the point must exist and equal the function's value at that point [p. 216], which requires continuity. Since a jump discontinuity violates continuity, a function with a derivative cannot have a jump there.

## 10. How do we get the exact speed at one moment from average speeds over shorter and shorter times?

To get the exact speed at one moment, you take the limit of the average velocities as the time interval approaches zero [p. 136].

The material explains that instantaneous velocity is defined as the value that average velocities approach on intervals $[a, t]$ and $[t, a]$ as $t$ gets closer to $a$ [p. 136]. This process of letting time values approach a specific point in an expression is called taking a limit [p. 136].

## 11. How do I differentiate x raised to the power x?

The provided material does not contain instructions on how to differentiate $x^x$.

The text covers the Power Rule for differentiating functions of the form $f(x) = x^n$ where $n$ is a constant integer or rational number [p. 257] [p. 301: not a retrieved page]. It also mentions that the power rule does not apply to functions where a constant is raised to a variable power, such as $f(x) = 3^x$ [p. 257], but it does not provide a method for differentiating a function where both the base and the exponent are variables (like $x^x$).

> Note: The answer refers to p. 301, which was not retrieved. Do not rely on those claims.

## 12. How do derivatives tell a company what it costs to make one more item?

Derivatives tell a company what it costs to make one more item by calculating the **marginal cost**, which is defined as the derivative of the cost function [p. 279].

Specifically, if $C(x)$ represents the total cost of producing $x$ items, then the marginal cost $MC(x)$ is equal to $C'(x)$ [p. 279]. This value approximates the actual change in cost associated with producing one additional item [p. 279].

## 13. What does L'Hôpital's Rule say?

Not in the material. The closest pages found are: p. 152, p. 154, p. 217.

## 14. What does the Mean Value Theorem say?

Not in the material. The closest pages found are: p. 196, p. 198, p. 187.

## 15. How do I integrate x times e^x by parts?

Not in the material. The closest pages found are: p. 339, p. 331, p. 328.
