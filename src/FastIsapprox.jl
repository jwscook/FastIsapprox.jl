module FastIsapprox

using LinearAlgebra

export fastisapprox

"""
    fastisapprox(n,x,y,atol,rtol,nans)

...
# Arguments
- `n`: normalisation
- `x`: compare this
- `y`: with that
- `atol`: absolute tolerance
- `rtol`: relative tolerance
- `nans`: whether to treat NaNs as equal
...

# Example
```julia
```
"""
function fastisapprox(n, x, y, atol, rtol, nans)
  (n <= max(abs2(atol), abs2(rtol) * max(x, y))) && return true
  return nans ? (isnan(x) && isnan(y)) : false
end

function fastisapprox(A::Number, B::Number; atol, rtol, nans)
  n = abs2(A - B)
  x, y = abs2(A), abs2(B)
  return fastisapprox(n, x, y, atol, rtol, nans)
end

function fastisapprox(A::AbstractArray{T, N}, B::AbstractArray{T, N};
    atol, rtol, nans) where {T, N}
  n = x = y = zero(real(T))
  @inbounds @simd for i in eachindex(A, B)
    a, b = A[i], B[i]
    n += abs2(a - b)
    x += abs2(a)
    y += abs2(b)
  end
  return fastisapprox(n, x, y, atol, rtol, nans)
end

end # module FastIsapprox
