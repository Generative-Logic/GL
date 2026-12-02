(EnumerationSet2[a,b,M]) :=
(&
	(>[x]
		(in[x,M])
		!(&!(=[a,x])!(=[b,x]))
	)
	(>[x]
		!(&!(=[a,x])!(=[b,x]))
		(in[x,M])
	)
)