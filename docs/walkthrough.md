# How much of the spread is real?

[Watch the video](assets/astrafit-walkthrough.mp4?raw=true) · [Open the notebook](../examples/getting_started.ipynb) · [Read the statistical method](method.md)

This transcript follows the narrated example. The video uses a synthetic English voice. The [CSV](../examples/synthetic_data.csv) has 240 simulated rows. Row 75 is `data.iloc[74]` in Python.

## 00:00 · How much of the spread is real?

How much of the spread is real? Let's use AstraFit to separate measurement error from intrinsic scatter in a nonlinear relation.

## 00:07 · The nonlinear model

We know the answer in this simulation. The first input changes the height of the curve. The second tells us where we are along it. The third shifts the curve up. Even at fixed inputs, the response has some natural spread.

## 00:21 · One row of data

Load the measurements from the example file. Let's follow row 75. The first input is exact. The second has equal errors on both sides. The third input and the response each have a longer error bar on one side.

## 00:35 · Physical limits

Look closely at the third input. Its error bar extends past one. We know the true value is a fraction, so only values from zero to one are possible. We keep the observation and limit the range of possible true values.

## 00:49 · The Python fit

The fit call makes two different kinds of limits explicit. Constraints apply to the true inputs. Bounds keep the decay coefficient at or above zero. Choosing quadrature lets us evaluate the curve directly at possible inputs.

## 01:03 · Weighted integration

We don't know the true inputs for this row. So which values should we use? AstraFit tries 512 pairs here. Brighter dots carry more weight. The weights depend on the measurement errors and the distribution of inputs learned from the data.

## 01:18 · The likelihood of a row

Each pair gives a possible mean response. We combine these possibilities with intrinsic scatter, then account for the measurement error in the response. The height of the final curve at our observation tells us how well this model explains the row.

## 01:31 · The optimizer

A least-squares fit gives us a starting point. AstraFit adjusts the coefficients, the scatter, and the input distribution together, using all the rows and the priors. Watch the scatter estimate fall as the fit accounts for measurement errors.

## 01:45 · Parameter recovery

Now compare the results with the values used to generate the data. We recover an intrinsic scatter of 0.11, close to the simulated value of 0.12. The standard errors describe uncertainty around this fit.

## 01:59 · True versus predicted

We saved the true response before adding measurement error. It never enters the fit. Compare it with the predicted mean. Points near the diagonal agree closely. These are the same rows we fitted. How well would we predict new ones?

## 02:13 · Three-fold cross-validation

To find out, split the data into three groups. Train on two and predict the third, then rotate. On held-out measurements, the exponential model has less than half the prediction error of the quadratic alternative.

## 02:27 · LaTeX export

You can export the fitted equation with its coefficient errors. Open the example notebook to run the fit, inspect the results, and try a different relation.

[Return to the README](../README.md#walkthrough)
