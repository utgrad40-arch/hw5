import numpy as np

np.set_printoptions(precision=3, suppress=True)

def check_matrix(A, name):
    print(f"\n{name}")
    print(A)

    # Check if symmetric
    print("Symmetric:", np.allclose(A, A.T))

    # Find eigenvalues and eigenvectors
    values, vectors = np.linalg.eig(A)

    print("Eigenvalues:")
    print(values)

    print("Eigenvectors (each column is one eigenvector):")
    print(vectors)

    # Check if eigenvectors are orthogonal
    print("V^T V =")
    print(vectors.T @ vectors)

    print("Orthogonal eigenvectors:", np.allclose(vectors.T @ vectors, np.eye(A.shape[0])))

    # Check if matrix is positive semidefinite
    print("Positive semidefinite:", np.all(values >= -1e-10))


# 1. Random symmetric matrix
B = np.random.randint(1, 6, (3, 3))
A1 = (B + B.T) / 2
check_matrix(A1, "Random Symmetric Matrix")

# 2. Random positive semidefinite matrix
C = np.random.randint(1, 6, (3, 3))
A2 = C.T @ C
check_matrix(A2, "Random Positive Semidefinite Matrix")

# 3. Random non-symmetric matrix
A3 = np.random.randint(1, 6, (3, 3))
check_matrix(A3, "Random Non-Symmetric Matrix")
