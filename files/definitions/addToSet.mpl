(addToSet[M,a,L]) :=
(&
	(>[x]
		(in[x,L])
		!(&!(in[x,M])!(=[x,a]))
	)
	(>[x]
		!(&!(in[x,M])!(=[x,a]))
		(in[x,L])
	)
)
