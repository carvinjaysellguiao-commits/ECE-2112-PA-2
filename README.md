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

Expected Output:
array([[48, 11, 15, 67, 21],
       [11, 41, 13, 66, 24],
       [71, 79, 53, 67, 70],
       [77, 35, 91, 19, 96],
       [35, 54, 37, 41, 17]])
```
This cell imports NumPy, sets a fixed random seed for reproducibility, and generates a 5×5 array of random integers stored in X.

```python
mean = np.mean(X)
std = np.std(X)

Expected Output:
Mean: np.float64(46.36)
Std: np.float64(25.864075471588002)
```
This cell computes the mean and standard deviation of all elements in the array using NumPy’s built-in functions.

```python
X_normalized = (X - mean) / std

Expected Output:
array([[ 0.06340841, -1.36714726, -1.2124926 ,  0.79801809, -0.98051059],
       [-1.36714726, -0.20723725, -1.28981993,  0.75935442, -0.86451959],
       [ 0.95267275,  1.26198209,  0.25672675,  0.79801809,  0.91400909],
       [ 1.18465476, -0.43921926,  1.72594609, -1.05783793,  1.91926443],
       [-0.43921926,  0.29539042, -0.36189192, -0.20723725, -1.13516526]])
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

Expected Output:
array([  1,   2,   3,   4,   5,   6,   7,   8,   9,  10,  11,  12,  13,
        14,  15,  16,  17,  18,  19,  20,  21,  22,  23,  24,  25,  26,
        27,  28,  29,  30,  31,  32,  33,  34,  35,  36,  37,  38,  39,
        40,  41,  42,  43,  44,  45,  46,  47,  48,  49,  50,  51,  52,
        53,  54,  55,  56,  57,  58,  59,  60,  61,  62,  63,  64,  65,
        66,  67,  68,  69,  70,  71,  72,  73,  74,  75,  76,  77,  78,
        79,  80,  81,  82,  83,  84,  85,  86,  87,  88,  89,  90,  91,
        92,  93,  94,  95,  96,  97,  98,  99, 100])
```
This cell generates the first 100 positive integers.
```python
cube = arr**3
C = cube.reshape(10,10)

Expected Output:
Shape of C:  [[      1       8      27      64     125     216     343     512     729
     1000]
 [   1331    1728    2197    2744    3375    4096    4913    5832    6859
     8000]
 [   9261   10648   12167   13824   15625   17576   19683   21952   24389
    27000]
 [  29791   32768   35937   39304   42875   46656   50653   54872   59319
    64000]
 [  68921   74088   79507   85184   91125   97336  103823  110592  117649
   125000]
 [ 132651  140608  148877  157464  166375  175616  185193  195112  205379
   216000]
 [ 226981  238328  250047  262144  274625  287496  300763  314432  328509
   343000]
 [ 357911  373248  389017  405224  421875  438976  456533  474552  493039
   512000]
 [ 531441  551368  571787  592704  614125  636056  658503  681472  704969
   729000]
 [ 753571  778688  804357  830584  857375  884736  912673  941192  970299
  1000000]]
```
This cell reshapes the cubed values into a 10×10 matrix.
```python
div_by_4 = C[C % 4 == 0]

Expected Output:
Values Divisible by 4
[      8      64     216     512    1000    1728    2744    4096    5832
    8000   10648   13824   17576   21952   27000   32768   39304   46656
   54872   64000   74088   85184   97336  110592  125000  140608  157464
  175616  195112  216000  238328  262144  287496  314432  343000  373248
  405224  438976  474552  512000  551368  592704  636056  681472  729000
  778688  830584  884736  941192 1000000]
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

Expected Output:
Squares: 
 [[   1    4    9   16   25   36]
 [  49   64   81  100  121  144]
 [ 169  196  225  256  289  324]
 [ 361  400  441  484  529  576]
 [ 625  676  729  784  841  900]
 [ 961 1024 1089 1156 1225 1296]]
```
This cell reshapes the squared values into a 6×6 matrix.
```python
square_mean = square.mean()

Expected Output:
Mean:  450.1666666666667

```
This cell calculates the mean of all elements in the array.
```python
above_mean = square[square > square_mean]

Expected Output:
Values above mean: 
 [ 484  529  576  625  676  729  784  841  900  961 1024 1089 1156 1225
 1296]
```
This cell filters values strictly greater than the computed mean.
<br>

Thank you for Reading!
<br>
To download and check the exact file, kindly proceed here: [Programming Assignment 2](ECE_2112_PA_2.ipynb). Thanks!
### README File Version History:**
<br>
August 27, 2026 - Initial README Upload and Draft
<br> 
August 31, 2026 - README Draft Update and Upload of Jupyter Notebook
<br>
September 3, 2026 - Finalization and Updates of Notebook
