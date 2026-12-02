(appendToSequence[n,a,f,g]) :=
(&
	(>[i,p]
		(in2[i,p,g])
		!(&!(in2[i,p,f])!(&(=[i,n])(=[p,a])))
	)
	(>[i,p]
		!(&!(in2[i,p,f])!(&(=[i,n])(=[p,a])))
		(in2[i,p,g])
	)
)
