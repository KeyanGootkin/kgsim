"""calculate the structure function of arrays and fields"""
# !==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==
# >-|===|>                                    Imports                                     <|===|-<
# !==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==
from math import sqrt
from collections.abc import Iterable
from kbasic import verbose_bar, Tex
from numpy import ndarray, array, mgrid, random, floor_divide, hypot, where, roll, interp, log10, \
    argsort
from numpy import abs as npabs
from numpy import mean as npmean

# !==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==
# >-|===|>                                   Functions                                    <|===|-<
# !==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==
def select_random_pixels(image: ndarray, fill_fraction):
    """select fill_fraction of pixels of image randomly"""
    (Nx, Ny) = image.shape
    if fill_fraction==1:
        X2D, Y2D = mgrid[:Nx, :Ny]
        x, y = X2D.flatten(), Y2D.flatten()
        return x, y
    pixel_numbers = random.choice(
        image.size,
        size=int((image.size*fill_fraction)//1),
        replace=False
    )
    x = floor_divide(pixel_numbers, Nx)
    y = pixel_numbers % Nx
    return x, y

def single_point_single_lag_structure_function(i, j, p, u, l):
    """docstring"""
    (Nx, Ny) = u.shape
    # prepare annulus selection function
    grid = mgrid[-Nx//2:Nx//2, -Ny//2:Ny//2]
    grid = hypot(grid[0], grid[1])
    grid = where(grid//1 == l, True, False)
    in_annulus = lambda i, j: roll(grid, (i - Nx//2, j - Ny//2), axis=(0,1))
    return npmean(npabs(u[i,j] - u[in_annulus(i,j)])**p)

def single_structure_function(p, u, l, sample, verbose, _is_multi: bool = False):
    """
    for a single value of l, return the structure function

    Args:
        p (int): structure function order
        u (ndarray): the field to compute the structure function for
        l (int): lag
        sample (str|float): 'all' if you want to sample every point else the fraction 
            of possible points to select
        verbose (bool): whether to provide verbose output

    Returns:
        ndarray: The p^th order structure function of u with lag l
    """
    (Nx, Ny) = u.shape
    # select the pixels to calculate the structure function for
    x_selected, y_selected = select_random_pixels(u, 1 if sample=='all' else sample)
    # prepare annulus selection function
    grid = mgrid[-Nx//2:Nx//2, -Ny//2:Ny//2]
    grid = hypot(grid[0], grid[1])
    grid = where(grid//1 == l, True, False)
    in_annulus = lambda i, j: roll(grid, (i - Nx//2, j - Ny//2), axis=(0,1))
    if sample=='all':
        return array([
            # for pixel i,j
            npmean(
                # take the mean of |u_ij - u_annulus|^p for all values of u in the annulus
                npabs(u[i, j] - u[in_annulus(i, j)]) ** p
            ) for i,j in verbose_bar(zip(x_selected, y_selected), verbose, total=len(x_selected))
        ]).reshape(u.shape)
    br = verbose_bar(
        zip(x_selected, y_selected),
        verbose,
        desc=Tex(rf"calculate \mathcal[S]^{p}(\ell={l})").string,
        total=len(x_selected),
        position=1,
        leave=False
    )
    # take the mean of |u_ij - u_annulus|^p for all selected pixels
    return npmean(array([
            npmean(
                npabs(u[i, j] - u[in_annulus(i, j)]) ** p
            ) for i,j in br
        ]))

def S(
        p: int,
        u: ndarray,
        l: int|ndarray|list,
        sample: str|float = "all",
        verbose: bool = True
):
    """structure function factory

    Args:
        p (int): _description_
        u (ndarray): _description_
        l (int | ndarray | list): _description_
        sample (str | float, optional): _description_. Defaults to "all".
        verbose (bool, optional): _description_. Defaults to True.

    Returns:
        _type_: _description_
    """
    match l:
        # if l is a single number
        case int(): return single_structure_function(p,u,l,sample,verbose)
        # if we want to calculate a series of l's
        case Iterable():
            lbar = verbose_bar(l, verbose, total=len(l), position=0)
            return array([
                single_structure_function(p,u,li,sample,False,_is_multi=True) for li in lbar
            ])

def log_interp(x_interp, x, y):
    """perform interpolation in logspace"""
    return 10**interp(log10(x_interp), log10(x), log10(y))

def sonic_scale(u, sample=0.01, tolerance=0.05, Ntries=10, return_spectrum=False, verbose=True):
    """compute the lag at which S(1, u, l)=1"""
    du = lambda li: S(1, u, li, verbose=False, sample=sample)

    left = 1
    Sl = du(left)
    right = int(max(u.shape)//sqrt(2))
    Sr = du(right)
    assert Sl < 1 and Sr > 1, f"Sonic point {'above' if Sr < 1 else 'below'} inertial range of \
        {left}-{right} and {Sl}-{Sr}."

    guess = int(log_interp(1, [Sl, Sr], [left, right])//1)
    Sg = du(guess)
    Ng = 0

    all_l, all_s = [left, guess, right], [Sl, Sg, Sr]

    while npabs(Sg-1) > tolerance:
        if Sg>1:
            Sr=Sg
            right=guess
        else:
            Sl=Sg
            left=guess

        if left-right==1:
            if verbose: print("didn't hit tolerance, but guess range is 1")
            break
        guess = int(log_interp(1, [Sl, Sr], [left, right])//1)
        all_l.append(guess)
        Sg = du(guess)
        all_s.append(Sg)
        Ng+=1
        if Ng>=Ntries:
            if verbose: print(f"didn't hit tolerance of {tolerance} in {Ntries} tries")
            if verbose: print(f"S({guess})={Sg}")
            break
    if return_spectrum:
        sort = argsort(all_l)
        return guess, array(all_l)[sort], array(all_s)[sort]
    return guess
