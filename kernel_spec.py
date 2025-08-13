import torch
from gpytorch.kernels import Kernel
from gpytorch.kernels import RBFKernel

import torch.nn.functional as F
from gpytorch.kernels import LinearKernel, ConstantKernel
from gpytorch.kernels.kernel import Kernel
"""
Kernel specification
"""
class BinKernel(Kernel):
    """
    Binary kernel
    """

    def __init__(self, value, **kwargs):
        """
        :param value: positive value (i.e. value = 1)
        :param kwargs:
        """
        super(BinKernel, self).__init__(has_lengthscale=False, **kwargs)
        self.value = value

    def forward(self, x1, x2, **params):
        return (x1.squeeze(-1).unsqueeze(-1)+x2.squeeze(-1).unsqueeze(-2) == 2).type(torch.double)

################################################################################################################
# class CatKernel(Kernel):
#     """
#     Categorical kernel
#     """

#     def forward(self, x1, x2, last_dim_is_batch=False, **param):
#         return (x1.squeeze(-1).unsqueeze(-1)-x2.squeeze(-1).unsqueeze(-2) == 0).type(torch.double)
###################################################################################################################3
class CatKernel(Kernel):
    """
    Categorical kernel with memory debugging
    """

    def forward(self, x1, x2, last_dim_is_batch=False, **param):
        # Memory check before computation
        self.print_memory_stats("Before CatKernel computation")
        
        x1_s = x1.squeeze(-1)  # Shape: (B, N)
        x2_s = x2.squeeze(-1)  # Shape: (B, M)
        
        batch_size, n_points = x1_s.shape
        m_points = x2_s.shape[1]
        matrix_size = n_points * m_points
        
        print(f"CatKernel matrix info:")
        print(f"  - Input shapes: x1={x1.shape}, x2={x2.shape}")
        print(f"  - After squeeze: x1_s={x1_s.shape}, x2_s={x2_s.shape}")
        print(f"  - Matrix size: {n_points} x {m_points} = {matrix_size:,} elements")
        print(f"  - Estimated memory needed: {matrix_size * batch_size * 8 / (1024**2):.2f} MB")
        
        self.print_memory_stats("After shape analysis")
        
        chunk_size = 512
        row_chunks = []
        
        for i in range(0, n_points, chunk_size):
            chunk_end = min(i + chunk_size, n_points)
            chunk_rows = chunk_end - i
            
            print(f"Processing chunk {i//chunk_size + 1}/{(n_points + chunk_size - 1)//chunk_size}")
            print(f"  - Chunk rows: {i} to {chunk_end-1} ({chunk_rows} rows)")
            
            # Memory before chunk
            self.print_memory_stats(f"Before chunk {i//chunk_size + 1}")
            
            try:
                x1_chunk = x1_s[:, i:chunk_end]  # Shape: (B, chunk_rows)
                
                # Memory after extracting chunk
                chunk_size_mb = (batch_size * chunk_rows * m_points * 8) / (1024**2)
                print(f"  - Expected chunk memory: {chunk_size_mb:.2f} MB")
                
                comparison_chunk = (x1_chunk.unsqueeze(-1) == x2_s.unsqueeze(1))
                row_chunks.append(comparison_chunk)
                
                # Memory after computation
                self.print_memory_stats(f"After chunk {i//chunk_size + 1} computation")
                
            except RuntimeError as e:
                print(f"ERROR in chunk {i//chunk_size + 1}: {e}")
                self.print_memory_stats("After error")
                raise
        
        print("Concatenating chunks...")
        self.print_memory_stats("Before concatenation")
        
        try:
            full_kernel = torch.cat(row_chunks, dim=1)
            self.print_memory_stats("After concatenation")
            
            result = full_kernel.to(x1.device, torch.double)
            self.print_memory_stats("After final conversion")
            
            return result
            
        except RuntimeError as e:
            print(f"ERROR during concatenation: {e}")
            self.print_memory_stats("After concatenation error")
            raise
    
    def print_memory_stats(self, stage):
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated() / (1024**3)
            cached = torch.cuda.memory_reserved() / (1024**3)
            max_allocated = torch.cuda.max_memory_allocated() / (1024**3)
            
            # Get available memory
            total_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            free_memory = total_memory - cached
            
            print(f"GPU Memory [{stage}]:")
            print(f"  - Allocated: {allocated:.3f} GB")
            print(f"  - Cached/Reserved: {cached:.3f} GB")
            print(f"  - Max Allocated: {max_allocated:.3f} GB")
            print(f"  - Total GPU Memory: {total_memory:.3f} GB")
            print(f"  - Free Memory: {free_memory:.3f} GB")
            print(f"  - Memory Utilization: {(cached/total_memory)*100:.1f}%")
            print()

# class CatKernel(Kernel):
#     """
#     Memory-efficient categorical kernel with matrix chunking
#     """
    
#     def __init__(self, chunk_size=500, **kwargs):
#         super().__init__(has_lengthscale=False, **kwargs)
#         self.chunk_size = chunk_size
    
#     def forward(self, x1, x2, diag=False, last_dim_is_batch=False, **param):
#         x1_squeezed = x1.squeeze(-1)  # Shape: [batch, n]
#         x2_squeezed = x2.squeeze(-1)  # Shape: [batch, m]
        
#         if diag:
#             return (x1_squeezed == x2_squeezed).type(torch.double)
#         else:
#             batch_size = x1_squeezed.shape[0]
#             n_points = x1_squeezed.shape[1]
#             m_points = x2_squeezed.shape[1]
            
#             # Calculate matrix size and decide on chunking
#             matrix_size = n_points * m_points
            
#             if matrix_size < 100000:  # Small matrix - compute directly
#                 x1_expanded = x1_squeezed.unsqueeze(-1)
#                 x2_expanded = x2_squeezed.unsqueeze(-1)
#                 distances = torch.cdist(x1_expanded, x2_expanded, p=float('inf'))
#                 return (distances == 0).type(torch.double)
            
#             else:  # Large matrix - use chunking
#                 print(f"Large matrix detected ({matrix_size} elements). Using chunking with chunk_size={self.chunk_size}")
                
#                 # Initialize result tensor
#                 result = torch.zeros(batch_size, n_points, m_points, dtype=torch.double, device=x1.device)
                
#                 # Process in chunks
#                 for i in range(0, n_points, self.chunk_size):
#                     i_end = min(i + self.chunk_size, n_points)
                    
#                     for j in range(0, m_points, self.chunk_size):
#                         j_end = min(j + self.chunk_size, m_points)
                        
#                         # Clear GPU cache before each chunk
#                         torch.cuda.empty_cache()
                        
#                         # Extract chunks
#                         x1_chunk = x1_squeezed[:, i:i_end]  # [batch, chunk_size]
#                         x2_chunk = x2_squeezed[:, j:j_end]  # [batch, chunk_size]
                        
#                         # Compute kernel for this chunk
#                         chunk_result = (x1_chunk.unsqueeze(-1) == x2_chunk.unsqueeze(-2)).type(torch.double)
                        
#                         # Store result
#                         result[:, i:i_end, j:j_end] = chunk_result
                
#                 return result



# # Instead of using CatKernel, use this function
# def categorical_kernel_torch(x1, x2):
#     """
#     Memory-efficient categorical kernel using PyTorch operations
#     """
#     # Remove the last dimension
#     x1_squeezed = x1.squeeze(-1)  # Shape: [8, 2568]
#     x2_squeezed = x2.squeeze(-1)  # Shape: [8, 2568]
    
#     # Use torch.eq for element-wise comparison
#     # This is more memory efficient than manual broadcasting
#     return torch.eq(x1_squeezed.unsqueeze(-1), x2_squeezed.unsqueeze(-2)).type(torch.double)



# class EfficientCatKernel(Kernel):
#     """
#     More efficient categorical kernel using GPyTorch's infrastructure
#     """
    
#     def __init__(self, **kwargs):
#         super().__init__(has_lengthscale=False, **kwargs)
    
#     def forward(self, x1, x2, diag=False, **params):
#         if diag:
#             # For diagonal, just compare corresponding elements
#             return (x1.squeeze(-1) == x2.squeeze(-1)).type(torch.double)
#         else:
#             # Use torch.cdist for efficient distance computation
#             x1_flat = x1.squeeze(-1).unsqueeze(-1)  # [batch, n, 1]
#             x2_flat = x2.squeeze(-1).unsqueeze(-1)  # [batch, m, 1]
            
#             # Compute pairwise distances (0 = same category, >0 = different)
#             distances = torch.cdist(x1_flat, x2_flat, p=0)  # L0 norm
            
#             # Convert to categorical kernel (1 if same, 0 if different)
#             return (distances == 0).type(torch.double)


# def categorical_to_onehot_kernel(x1, x2, num_categories):
#     """
#     Convert categorical to one-hot and use linear kernel
#     """
#     # Convert to one-hot
#     x1_onehot = F.one_hot(x1.squeeze(-1).long(), num_categories).float()
#     x2_onehot = F.one_hot(x2.squeeze(-1).long(), num_categories).float()
    
#     # Use linear kernel (dot product)
#     return torch.matmul(x1_onehot, x2_onehot.transpose(-1, -2))

# def sklearn_categorical_kernel(x1, x2):
#     """
#     Use sklearn's categorical kernel
#     """
#     x1_np = x1.squeeze(-1).cpu().numpy()
#     x2_np = x2.squeeze(-1).cpu().numpy()
    
#     # Compute kernel matrix
#     kernel_matrix = sklearn_cat_kernel(x1_np, x2_np)
    
#     return torch.tensor(kernel_matrix, dtype=torch.double, device=x1.device)


# class CatKernel(Kernel):
#     """
#     Memory-efficient categorical kernel using torch.cdist
#     """
    
#     def forward(self, x1, x2, diag=False, last_dim_is_batch=False, **param):
#         x1_squeezed = x1.squeeze(-1)
#         x2_squeezed = x2.squeeze(-1)
        
#         if diag:
#             return (x1_squeezed == x2_squeezed).type(torch.double)
#         else:
#             # Use torch.cdist for efficient computation
#             # This is highly optimized and memory-efficient
#             x1_expanded = x1_squeezed.unsqueeze(-1)  # [batch, n, 1]
#             x2_expanded = x2_squeezed.unsqueeze(-1)  # [batch, m, 1]
            
#             # Compute distances efficiently
#             distances = torch.cdist(x1_expanded, x2_expanded, p=float('inf'))
            
#             # Convert to categorical kernel (1 if same, 0 if different)
#             return (distances == 0).type(torch.double)
##########################################################################
class CatKernelMod(Kernel):
    """
    A modified categorical kernel that ensures that each instance is independent.
    See: https://arxiv.org/abs/1912.03549
    """

    def __init__(self, num, **kwargs):
        """
        :param num: number of unique instances
        :param kwargs:
        """
        super(CatKernelMod, self).__init__(has_lengthscale=False, **kwargs)
        self.num = num

    def forward(self, x1, x2, **params):
        x1_mesh, x2_mesh = torch.meshgrid([x1.view(-1), x2.view(-1)])
        id_kern = (x1_mesh - x2_mesh == 0).double()
        other_kern = (x1_mesh - x2_mesh != 0).double()
        other_kern = (-1/(self.num - 1)) * other_kern

        return id_kern + other_kern


def RbfKernel(active_dims, batch_shape=None):
    """
    RBF kernel specification
    :param active_dims: index of covariate from auxiliary covariate matrix
    :return: instance of GPyTorch RBFKernel
    """
    if batch_shape is None:
        rbfKernel = RBFKernel(active_dims=active_dims)
    else:
        rbfKernel = RBFKernel(active_dims=active_dims, batch_shape=batch_shape)
    rbfKernel.initialize(lengthscale=2.5)
    return rbfKernel
