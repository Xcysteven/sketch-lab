"""Final comparison on a new 600-drawing sample after selecting the model."""
from audit100 import run, OUT

if __name__=='__main__':
    run('confirmation',40_000_000,300,exclude=(OUT/'audit',))
