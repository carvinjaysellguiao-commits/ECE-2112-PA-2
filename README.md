# ECE-2112-PA-2
Made by: Carvin Jaysell D. Guiao | 2ECE-D
<br>
This project implements a simple data processing system in Python using NumPy. It demonstrates structured data manipulation, transformation, and visualization using a modular notebook format in Google Colab.

## A. Reproducible Normalization Problem
The objective of this problem is to generate a reproducible NumPy array and apply normalization using vectorized operations. It aims to demonstrate the ability to compute the mean and standard deviation of an array and transform the data such that the resulting normalized array has a mean of approximately zero and a standard deviation of approximately one.

```python
import numpy as np

np.random.seed(2112)
X = np.random.randint(10, 101, size=(5,5))
```
This cell imports NumPy, sets a fixed random seed for reproducibility, and generates a 5×5 array of random integers stored in X.

```python
mean = np.mean(X)
std = np.std(X)
```
This cell computes the mean and standard deviation of all elements in the array using NumPy’s built-in functions.

```python
X_normalized = (X - mean) / std
```
This cell applies the normalization formula element-wise using vectorized operations, producing a standardized array.

```python
X_mean = np.mean(X_normalized) #Output: 0.0
X_std = np.std(X_normalized) #Output: 0.99999
```
This cell also computes the mean and standard deviation, but for the <code>X_normalized</code> - therefore, expecting the results of a mean of 0 and a standard deviation of 0.999 or 1
## B. Cubes Divisible by 4 Problem
The objective of this problem is to perform element-wise operations, reshape arrays, and apply Boolean filtering to extract values divisible by four.

```python
import numpy as np

arr = np.arange(1, 101)
cube = arr**3
```
This cell generates the first 100 positive integers and computes their cubes using vectorized exponentiation.
```python
C = cube.reshape(10,10)
```
This cell reshapes the cubed values into a 10×10 matrix.
```python
div_by_4 = C[C % 4 == 0]
```
This cell filters the elements divisible by 4 using a Boolean condition, preserving NumPy’s row-major order.

## C. Above-Mean Squares Problem
The objective of this problem is to compute array statistics and apply Boolean filtering to select values greater than the mean.

```python
import numpy as np

numbr = np.arange(1, 37)
square = numbr**2
```
This cell creates the squares of the first 36 positive integers.

```python
square = square.reshape(6, 6)
```
This cell reshapes the squared values into a 6×6 matrix.
```python
square_mean = square.mean()
```
This cell calculates the mean of all elements in the array.
```python
above_mean = square[square > square_mean]
```
This cell filters values strictly greater than the computed mean.
<br>

Thank you for Reading!
<br>
To download and check the exact file, kindly proceed here: [Programming Assignment 2](ECE_2112_PA_2.ipynb). Thanks!
#### README File Version History:**
<br>
August 27, 2026 - Initial README Upload and Draft
<br> 
August 31, 2026 - README Draft Update and Upload of Jupyter Notebook
<br>
September 3, 2026 - Finalization and Updates of Notebook
