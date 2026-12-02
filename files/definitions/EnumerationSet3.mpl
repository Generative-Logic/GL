(EnumerationSet3[a,b,c,M]) :=
(&
	(>[x]
		(in[x,M])
		!(&(&!(=[a,x])!(=[b,x]))!(=[c,x]))
	)
	(>[x]
		!(&(&!(=[a,x])!(=[b,x]))!(=[c,x]))
		(in[x,M])
	)
)