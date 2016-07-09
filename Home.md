### Welcome to the Movie-Recommendation-Engine wiki! 

***

This is a **collaborative filtering algorithm** for creating a movie recommendation engine. I have used the 100k dataset from Grouplens and added in my own ratings to it. 

**The Data**   
100k ratings from 944 users (including me) spanning 1682 movies (with each user rating a subset of movies)
 
The first step in building the recommendation engine is to create a Movie x User matrix which contains the ratings that each user has given to different movies. Note that this is quite a sparse matrix because each user rates only a small subset of movies. Alongside this is a matrix r where: r<sub>ij</sub> = 1 if movie i has been rated by user j, and 0 otherwise. This is used to identify the actual ratings in the matrix while manipulating the data.  

The **ratings are 'normalized'** by subtracting out the mean rating of each user from all of their ratings. This helps level-set the ratings given by different users. Here's the script I used for this:
```python 
for idx in range(1,num_users+1):  
    user_index_list = df_userdata[df_userdata[userID] == idx].index  
    mean_rating = round(df_userdata[weight].loc[user_index_list].mean(),2)  
    df_userdata[normalized_weight].loc[user_index_list] = df_userdata[weight].loc[user_index_list] - mean_rating  
```

**Training**  
The algorithm is treated like a **linear regression** problem where each movie is represented by an n-dimensional vector x and each user by an n-dimensional vector theta such that: x<sub>i</sub>.transpose(theta<sub>j</sub>) = Predicted Rating of movie i by user j.  

Training of the dataset entails minimizing a cost function which is a sum <sub>over all ratings</sub> {predicted rating - actual rating}<sup>2</sup>, and quantifies of how far the predicted values are from the actual. A built-in minimizer (**fmin_l_bfgs_b from scipy.optimize**) is used to minimize the cost function. In order to do this the **cost** as well as **gradient** are fed into this minimizer to compute optimal values for theta and x. Important model parameters include **n** (number of 'features' by which we want to describe movies and users) and **lambda** which is a regularization term that makes sure we don't overfit the model by predicting very large values for x and theta. x and theta are unrolled into a vector called params and y is the matrix of actual ratings.

The code for cost and gradient functions looks like this:  
```python
def costfunction(params, y, r, n, num_items, num_users,lam):
    # cost function for linear regression. the params variable contains feature vector for movies (x) 
    # and that for users (theta) all unrolled into one vector - params
    # n: number of features, lam: regularization term
    
    x = params[0:num_items*n].reshape(num_items,n)
    theta = params[num_items*n : len(params)].reshape(num_users,n)
    prod_mat = (x.dot(np.transpose(theta)) - y)**2
    J = 1.0/2*sum(sum(prod_mat*r)) + (lam/2)*sum(sum(theta**2)) + (lam/2)*sum(sum(x**2))
    return J
```
```python
def gradient(params, y, r, n, num_items, num_users,lam):
    # gradient function for linear regression. the params variable contains feature vector for movies (x) 
    # and that for users (theta) all unrolled into one vector.
    # n: number of features, lam: regularization term
    
    x = params[0:num_items*n].reshape(num_items,n)
    theta = params[num_items*n : len(params)].reshape(num_users,n)
    grad_mat = (x.dot(np.transpose(theta)) - y)*r
    x_grad = grad_mat.dot(theta) + lam*x
    theta_grad = np.transpose(grad_mat).dot(x) + lam*theta
    params_grad = np.c_[[x_grad.flatten()],[theta_grad.flatten()]].flatten()
    return params_grad
```

The minimizer, where we plug in the theta and x combined as params and other arguments needed for the optimization:
```python
params_model = op.fmin_l_bfgs_b(costfunction, params, fprime = gradient, 
                                args = (y_norm, r, n, num_items, num_users,lam), 
                                        factr = 1000, pgtol=1e-07, maxiter = 2000)
```
Once x and theta are trained, x<sub>i</sub>.transpose(theta<sub>j</sub>) can be used to predict how user j would rate movie i.  

**Model Parameters**
In optimizing the predictive ability of the algorithm, I look at the r<sup>2</sup> fit of the training set for model parameters n (number of features) and lambda (the regularization term). In this first iteration of this algorithm, I did not split the data into a training and validation set (mostly because the data is a little sparse). Instead, I look at some of the predictions from different model parameters as an added pointer to determine what range of values for these parameters give a model with good predictive ability.

Here are a couple of plots giving a sense of what happens to the model over a range of n and lambda:  

![](https://github.com/rekharajaram/Movie-Recommendation-Engine/blob/master/Recommendation%20Engine%20Collaborative%20Filtering_14_1.png)
![](https://github.com/rekharajaram/Movie-Recommendation-Engine/blob/master/Recommendation%20Engine%20Collaborative%20Filtering_16_1.png)

I see the following trends:  
1. For a given lambda, when we increase n, the r<sup>2</sup> increases up to a point. At n > 100, we no longer see much improvement in model fit with increase in n. This tell us that **n=100 is likely a sufficient number of features** to model this system.  
2. As we increase lambda, the fit monotonically decreases. This is expected, since an increase in lambda implies smaller model parameters (theta and x), and we are driving towards underfitting.  

A large r<sup>2</sup> does not necessarily imply a good model, since we are likely overfitting in many cases - especially where n is large and lambda is small. The following plots show the distribution of predicted vs actual rating across the range of r<sup>2</sup> with the one on the left likely showing high variance, and the one on the right showing high bias.

![](https://github.com/rekharajaram/Movie-Recommendation-Engine/blob/master/Recommendation%20Engine%20Collaborative%20Filtering_19_0.png)
![](https://github.com/rekharajaram/Movie-Recommendation-Engine/blob/master/Recommendation%20Engine%20Collaborative%20Filtering_24_0.png)

With n = 100, I predicted top and bottom recommendations for myself for a range of lambda. A lambda of 5-10 is ideal for good recommendations with a reasonably high r<sup>2</sup> (> 0.7). 

**n=100, lambda=10** gives the following 15 highest rated movies for me and can be considered the final model for this pass of the algorithm. On the next iteration, I will split the training data into test and validation splits.  

Movie Title | Predicted Rating | Actual Rating
--- | :---: | :---:
            Godfather, The (1972)    |          4.1         |   NaN
               Taxi Driver (1976)    |          4.1         |   NaN
           Field of Dreams (1989)    |          4.1         |     5
       Singin' in the Rain (1952)    |           4.0         |   NaN
              Citizen Kane (1941)    |           4.0         |   NaN
            Apocalypse Now (1979)    |           4.0         |    4
             Trainspotting (1996)    |           4.0         |   NaN
              Forrest Gump (1994)    |           4.0         |   NaN
                 Chinatown (1974)    |          4.0          |  NaN
     To Kill a Mockingbird (1962)    |           4.0         |  NaN
              Sunset Blvd. (1950)    |           4.0         |   NaN
             Donnie Brasco (1997)    |           4.0         |     5
                    Casino (1995)    |           3.9         |   NaN
             McHale's Navy (1997)    |           3.9         |   NaN
        Three Colors: Blue (1993)    |           3.9         |   NaN



***
