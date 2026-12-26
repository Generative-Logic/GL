(fermat[N,i0,s,+,*,i1,i2,n,f]) :=
!(>[k]
	(power[N,i0,s,+,*,i1,i2,n,k])
	(>[t]
		(power[N,i0,s,+,*,i1,i2,k,t])
		!(in2[t,f,s])
	)
)