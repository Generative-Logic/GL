(odd[N,s,*,i2,n]) :=
!(>[t]
	(in[t,N])
	!(&
		(even[N,*,i2,t])
		(in2[t,n,s])
	)
)